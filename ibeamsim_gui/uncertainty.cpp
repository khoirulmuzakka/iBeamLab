#include "window.h"
#include "spectrum_rate.h"
#include "uncertainty_report.h"

#include <uncertainty.h>
#include <QLocale>
#include <QAction>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QEventLoop>
#include <QFormLayout>
#include <QGroupBox>
#include <QLabel>
#include <QListWidget>
#include <QPushButton>
#include <QSpinBox>
#include <QTabWidget>
#include <QTemporaryDir>
#include <QTimer>
#include <QVBoxLayout>
#include <QtConcurrent/QtConcurrentRun>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stop_token>
#include <thread>
#include <utility>

namespace ibeamsim_gui {
namespace {
using Clock=std::chrono::steady_clock;
using Matrix=Eigen::MatrixXd;
using ibeamcore::Counts;
constexpr double missing=std::numeric_limits<double>::quiet_NaN();

struct AnalysisOptions {
    bool bootstrap=false;
    double confidence=.90;
    std::size_t replicas=64, threads=1, parallel=64;
    ibeamfit::Options optimizer;
};

struct Cancelled {};

void fillReport(UncertaintyReport &report,const ibeamfit::Result &center,double confidence) {
    for (const auto &name:center.parameter_names)
        report.names << QString::fromStdString(name);
    report.estimate=center.parameter_values;
    report.confidence=confidence;
    report.sampleLayers=center.experiment.sample.layers;
    report.deviation.assign(report.names.size(),missing);
    report.lower=report.upper=report.deviation;
}

void fillMatrices(UncertaintyReport &report,const Matrix &covariance) {
    const auto size=report.estimate.size();
    report.covariance.assign(size,Counts(size,missing));
    report.correlation=report.covariance;
    for (std::size_t i=0;i<size;++i)
        if (std::isfinite(covariance(i,i)))
            report.deviation[i]=std::sqrt(std::max(0.,covariance(i,i)));
    for (std::size_t i=0;i<size;++i)
        for (std::size_t j=0;j<size;++j) {
            report.covariance[i][j]=covariance(i,j);
            const auto scale=report.deviation[i]*report.deviation[j];
            if (scale>0)
                report.correlation[i][j]=std::clamp(covariance(i,j)/scale,-1.,1.);
        }
}

double quantile(const Counts &sorted,double q) {
    const auto index=q*(sorted.size()-1);
    const auto lower=static_cast<std::size_t>(index);
    const auto upper=std::min(lower+1,sorted.size()-1);
    return std::lerp(sorted[lower],sorted[upper],index-lower);
}

std::size_t workerLimit() { return std::max(1u,std::thread::hardware_concurrency()); }
}

struct Window::UncertaintyState {
    AnalysisOptions options;
    std::stop_source stop;
    std::atomic_size_t finished=0, spectra=0;
    Clock::time_point started=Clock::now();
    SpectrumRate spectrumRate;
    std::shared_ptr<UncertaintyReport> report;
    QString failure;

    void hessian(ibeamfit::Objective &objective,const ibeamfit::Result &center) {
        const auto token=stop.get_token();
        const auto n=objective.dimension();
        std::vector<std::pair<double,double>> bounds;
        minion::HessianOptions settings;
        settings.confidence_level=options.confidence;
        settings.batch_size=64;
        for (const auto &bound:objective.bounds()) {
            bounds.emplace_back(bound.minimum,bound.maximum);
            settings.parameter_scales.push_back(bound.maximum-bound.minimum);
        }
        Counts flat;
        auto evaluate=[&](const std::vector<Counts> &rows,void *) {
            if (token.stop_requested())
                throw Cancelled{};
            flat.clear();
            for (const auto &row:rows)
                flat.insert(flat.end(),row.begin(),row.end());
            Counts costs(rows.size());
            objective.evaluate_batch(flat,rows.size(),costs);
            spectra=objective.progress().spectra;
            if (token.stop_requested())
                throw Cancelled{};
            return costs;
        };
        const auto result=minion::Uncertainty(evaluate,center.coordinates,bounds).hessian(2.,settings);
        auto output=std::make_shared<UncertaintyReport>();
        fillReport(*output,center,options.confidence);
        output->summary=QString("Hessian · %1% confidence · %2 evaluations · rank %3/%4 · scale 2")
            .arg(100*options.confidence,0,'g',4).arg(result.nfev).arg(result.retained_rank).arg(n);
        for (const auto &warning:result.warnings)
            output->warnings << QString::fromStdString(warning);
        if (!result.uncertainty_complete)
            output->warnings << "The Hessian has unresolved modes. Available uncertainties are partial.";
        if (result.covariance_available) {
            Matrix jacobian=Matrix::Zero(center.parameter_values.size(),n);
            auto lower=center.coordinates,upper=center.coordinates;
            for (std::size_t j=0;j<n;++j) {
                const auto [lo,hi]=bounds[j];
                const auto step=(hi-lo)*1e-6;
                lower[j]=std::max(lo,center.coordinates[j]-step);
                upper[j]=std::min(hi,center.coordinates[j]+step);
                const auto a=objective.physical_values(lower), b=objective.physical_values(upper);
                for (std::size_t i=0;i<a.size();++i)
                    jacobian(i,j)=(b[i]-a[i])/(upper[j]-lower[j]);
                lower[j]=upper[j]=center.coordinates[j];
            }
            fillMatrices(*output,jacobian*result.covariance*jacobian.transpose());
            for (std::size_t j=0;j<n;++j)
                if (result.std[j]>0 && std::isfinite(result.ci_upper[j])) {
                    const auto z=(result.ci_upper[j]-center.coordinates[j])/result.std[j];
                    for (std::size_t i=0;i<output->estimate.size();++i) {
                        output->lower[i]=output->estimate[i]-z*output->deviation[i];
                        output->upper[i]=output->estimate[i]+z*output->deviation[i];
                    }
                    break;
                }
        }
        report=std::move(output);
    }

    void bootstrap(const ibeamfit::Problem &problem,const ibeamsim::CalculationSettings &calculation,
                   const ibeamfit::Result &center) {
        const auto token=stop.get_token();
        std::atomic_size_t next=0;
        std::vector<Counts> results(options.replicas);
        std::vector<QString> errors(options.replicas);
        const auto parallel=std::min(options.parallel,options.replicas);
        auto executor=options.threads>1 ? std::make_shared<ibeamsim::BatchExecutor>(
            std::min(workerLimit(),parallel*options.threads)) : nullptr;
        const auto fitReplica=[&](std::size_t i) {
            try {
                auto realization=problem;
                const auto &prediction=center.prediction.spectra.front().counts;
                auto &counts=realization.data.spectra.front().counts;
                // Keep the measured channel range and ROI, replacing every observation.
                std::mt19937_64 random(0xb34792a5ULL+i);
                for (std::size_t j=0;j<counts.size();++j) {
                    const double mean=j<prediction.size() ? prediction[j] : 0.;
                    if (!std::isfinite(mean) || mean<0.)
                        throw std::runtime_error("invalid Poisson mean in the fitted spectrum");
                    counts[j]=mean>0 ? static_cast<double>(std::poisson_distribution<std::uint64_t>(mean)(random)) : 0.;
                }
                ibeamsim::IBeamEngine engine(calculation,options.threads,executor);
                std::stop_callback cancel(token,[&]{engine.request_stop();});
                auto predictor=std::make_shared<ibeamfit::SimulatorPredictor>(engine);
                ibeamfit::Objective objective(std::move(realization),std::move(predictor));
                auto fitOptions=options.optimizer;
                fitOptions.seed+=static_cast<int>(i);
                std::size_t previous=0;
                const auto update=[&](const ibeamfit::Progress &progress) {
                    spectra.fetch_add(progress.spectra-previous,std::memory_order_relaxed);
                    previous=progress.spectra;
                    return token.stop_requested();
                };
                const auto fit=ibeamfit::fit(objective,std::move(fitOptions),update);
                update(objective.progress());
                if (token.stop_requested() && fit.status=="cancelled")
                    return;
                if (!fit.feasible())
                    throw std::runtime_error("fit returned no finite prediction");
                results[i]=fit.parameter_values;
            } catch (const std::exception &error) {
                if (token.stop_requested())
                    return;
                errors[i]=QString("Replica %1 · %2").arg(i+1).arg(QString::fromUtf8(error.what()));
            } catch (...) {
                if (token.stop_requested())
                    return;
                errors[i]=QString("Replica %1 · unknown fitting error").arg(i+1);
            }
            ++finished;
        };
        {
            std::vector<std::jthread> workers;
            workers.reserve(parallel);
            for (std::size_t j=0;j<parallel;++j)
                workers.emplace_back([&]{
                    while (!token.stop_requested()) {
                        const auto i=next.fetch_add(1,std::memory_order_relaxed);
                        if (i>=options.replicas)
                            return;
                        fitReplica(i);
                    }
                });
        }

        auto output=std::make_shared<UncertaintyReport>();
        fillReport(*output,center,options.confidence);
        std::vector<const Counts *> retained;
        for (std::size_t i=0;i<results.size();++i) {
            if (!errors[i].isEmpty())
                output->warnings << errors[i];
            else if (!results[i].empty())
                retained.push_back(&results[i]);
        }
        output->summary=QString("Bootstrap · %1% confidence · %2/%3 fits included%4")
            .arg(100*options.confidence,0,'g',4).arg(retained.size()).arg(options.replicas)
            .arg(token.stop_requested() ? " · stopped" : "");
        if (retained.size()>=2) {
            const auto size=output->estimate.size();
            Matrix draws(retained.size(),size);
            for (std::size_t i=0;i<retained.size();++i)
                for (std::size_t j=0;j<size;++j)
                    draws(i,j)=(*retained[i])[j];
            const Matrix centered=draws.rowwise()-draws.colwise().mean();
            fillMatrices(*output,centered.transpose()*centered/static_cast<double>(retained.size()-1));
            Counts sorted(retained.size());
            const auto tail=(1-options.confidence)/2;
            for (std::size_t j=0;j<size;++j) {
                for (std::size_t i=0;i<retained.size();++i)
                    sorted[i]=draws(i,j);
                std::sort(sorted.begin(),sorted.end());
                output->lower[j]=quantile(sorted,tail);
                output->upper[j]=quantile(sorted,1-tail);
            }
        } else {
            output->warnings << "At least two completed fits are required to estimate uncertainty.";
        }
        report=std::move(output);
    }
};

QWidget *Window::buildUncertainty() {
    auto *page=new QWidget;
    auto *layout=new QVBoxLayout(page);
    auto *group=new QGroupBox("Uncertainty");
    auto *form=new QFormLayout(group);
    layout->addWidget(group);
    const auto &saved=std::as_const(project_).section({"fitting","uncertainty"});
    auto *method=new QComboBox;
    method->setObjectName("uncertaintyMethod");
    method->addItems({"Hessian","Bootstrap"});
    method->setCurrentText(QString::fromStdString(saved["method"].value_or(std::string("Hessian"))));
    form->addRow("Method",method);
    auto *confidence=new QDoubleSpinBox;
    confidence->setDecimals(4);
    confidence->setRange(.0001,.9999);
    confidence->setSingleStep(.01);
    confidence->setValue(saved["confidence_level"].value_or(.90));
    form->addRow("Confidence level",confidence);
    auto save=[this](const char *key,const auto &value) {
        project_.section({"fitting","uncertainty"}).insert_or_assign(key,value);
        dirty_=true;
        refreshTitle();
    };
    connect(confidence,&QDoubleSpinBox::valueChanged,page,[=](double value){save("confidence_level",value);});
    auto *bootstrapGroup=new QGroupBox("Bootstrap replica fits");
    bootstrapGroup->setObjectName("uncertaintyBootstrap");
    auto *replicas=new QFormLayout(bootstrapGroup);
    layout->addWidget(bootstrapGroup);
    const auto integer=[&](const char *label,const char *key,int low,int high,int fallback) {
        auto *editor=new QSpinBox;
        editor->setObjectName(QString::fromLatin1(key));
        editor->setRange(low,high);
        editor->setValue(saved[key].value_or(fallback));
        replicas->addRow(label,editor);
        connect(editor,&QSpinBox::valueChanged,page,[=](int value){save(key,value);});
    };
    integer("N_replicas","n_replicas",2,100000,64);
    integer("N_threads per replica","threads_per_replica",1,static_cast<int>(workerLimit()),1);
    integer("N parallel replica fits","parallel_replica_fits",1,256,64);
    auto *optimizer=new QComboBox;
    for (const auto algorithm:ibeamfit::optimizer_algorithms())
        optimizer->addItem(QString::fromStdString(std::string(algorithm)));
    optimizer->setCurrentText(QString::fromStdString(saved["optimizer"].value_or(std::string("ARRDE"))));
    replicas->addRow("Optimizer",optimizer);
    connect(optimizer,&QComboBox::currentTextChanged,page,[=](const QString &value){save("optimizer",value.toStdString());});
    integer("Maxevals per replica fit","max_evals_per_replica",2,std::numeric_limits<int>::max(),2000);
    bootstrapGroup->setEnabled(method->currentText()=="Bootstrap");
    connect(method,&QComboBox::currentTextChanged,page,[=](const QString &value) {
        bootstrapGroup->setEnabled(value=="Bootstrap");
        save("method",value.toStdString());
    });
    uncertaintyReportButton_=new QPushButton("Show analysis report");
    uncertaintyReportButton_->setEnabled(bool(uncertaintyReport_));
    connect(uncertaintyReportButton_,&QPushButton::clicked,page,[this] {
        if (uncertaintyReport_)
            showUncertaintyReport(this,*uncertaintyReport_);
    });
    layout->addWidget(uncertaintyReportButton_);
    layout->addStretch();
    return page;
}

void Window::startUncertainty() {
    if (running_ || catalogJob_.isRunning() || !validFields())
        return;
    try {
        storeFittingSettings();
        const auto fittedCost=std::as_const(project_).section({"fitting"})["result"]["cost"].value<double>();
        if (!fittedCost || !std::isfinite(*fittedCost))
            throw std::invalid_argument("Run a fit before calculating uncertainty.");
        auto [problem,experiment]=makeFitProblem(true);
        const auto &saved=std::as_const(project_).section({"fitting","uncertainty"});
        auto state=std::make_shared<UncertaintyState>();
        auto &options=state->options;
        options.bootstrap=saved["method"].value_or(std::string("Hessian"))=="Bootstrap";
        options.confidence=saved["confidence_level"].value_or(.90);
        if (!(options.confidence>0 && options.confidence<1))
            throw std::invalid_argument("Confidence level must be between zero and one.");
        if (options.bootstrap) {
            options.replicas=std::clamp(saved["n_replicas"].value_or(64),2,100000);
            options.threads=std::clamp(saved["threads_per_replica"].value_or(1),1,static_cast<int>(workerLimit()));
            options.parallel=std::clamp(saved["parallel_replica_fits"].value_or(64),1,256);
            options.optimizer=makeOptimizerOptions(saved["optimizer"].value_or(std::string("ARRDE")));
            options.optimizer.max_evaluations=std::max(2,saved["max_evals_per_replica"].value_or(2000));
        }

        uncertaintyState_=state;
        appendLog("Info","Uncertainty analysis started");
        running_=true;
        simulateAction_->setEnabled(false);
        startFitAction_->setEnabled(false);
        uncertaintyAction_->setEnabled(false);
        stopCalculationAction_->setEnabled(true);
        lockAnalysisEditors(true);
        plotWarnings_->hide();
        plotStatus_->setToolTip({});
        plotStatus_->setText("Preparing uncertainty analysis…");
        if (!uncertaintyTimer_) {
            uncertaintyTimer_=new QTimer(this);
            uncertaintyTimer_->setTimerType(Qt::PreciseTimer);
            uncertaintyTimer_->setInterval(1000);
            connect(uncertaintyTimer_,&QTimer::timeout,this,[this]{updateUncertainty();});
        }
        uncertaintyTimer_->start();
        uncertaintyJob_.setFuture(QtConcurrent::run([state,snapshot=project_,problem=std::move(problem),
                                                      experiment=std::move(experiment),workers=fitWorkers_->value(),
                                                      fittedCost=*fittedCost] {
            try {
                const auto token=state->stop.get_token();
                if (token.stop_requested())
                    return;
                double maximumEnergy=experiment.setup.measurements.front().beam.energy;
                for (const auto &p:problem.parameters)
                    if (const auto *target=std::get_if<ibeamcore::ParameterTarget>(&p.target);
                        target && std::holds_alternative<ibeamcore::BeamEnergy>(*target))
                        maximumEnergy=std::max(maximumEnergy,p.bounds.maximum);
                auto calculation=snapshot.calculation(experiment,maximumEnergy);
                if (token.stop_requested())
                    return;
                ibeamsim::IBeamEngine engine(calculation,state->options.bootstrap ? 1 : workers);
                std::stop_callback cancel(token,[&]{engine.request_stop();});
                auto predictor=std::make_shared<ibeamfit::SimulatorPredictor>(engine);
                ibeamfit::Objective objective(problem,std::move(predictor));
                if (token.stop_requested())
                    return;
                const auto center=objective.best_result();
                if (!center.feasible() || center.prediction.spectra.size()!=1)
                    throw std::runtime_error("The fitted model could not produce a valid spectrum.");
                if (std::abs(center.cost-fittedCost)>1e-6*std::max(1.,std::abs(fittedCost)))
                    throw std::runtime_error("The current model or data differ from the saved fit. Run the fit again before calculating uncertainty.");
                if (!objective.dimension())
                    throw std::runtime_error("Select at least one free parameter.");
                if (state->options.bootstrap)
                    state->bootstrap(problem,calculation,center);
                else
                    state->hessian(objective,center);
                if (state->report)
                    state->report->sampleLayers=experiment.sample.layers;
            } catch (const Cancelled &) {
            } catch (const std::exception &error) {
                if (!state->stop.stop_requested())
                    state->failure=QString::fromUtf8(error.what());
            } catch (...) {
                if (!state->stop.stop_requested())
                    state->failure="Unknown uncertainty analysis error.";
            }
        }));
    } catch (const std::exception &exception) {
        error(QString::fromUtf8(exception.what()));
    }
}

void Window::stopUncertainty() {
    if (uncertaintyState_)
        uncertaintyState_->stop.request_stop();
}

void Window::updateUncertainty() {
    if (!uncertaintyState_)
        return;
    auto &state=*uncertaintyState_;
    const auto elapsed=std::chrono::duration<double>(Clock::now()-state.started).count();
    const auto spectra=state.spectra.load();
    const auto recent=state.spectrumRate.current(elapsed,spectra);
    const double average=elapsed>0. ? spectra/elapsed : 0.;
    const QLocale locale;
    const auto rate=QString("%1 / %2 spectra/s (current / avg)")
        .arg(locale.toString(recent,'f',recent>0. && recent<10. ? 1 : 0),
             locale.toString(average,'f',average>0. && average<10. ? 1 : 0));
    const auto stopping=state.stop.stop_requested() ? "Stopping · " : "";
    if (!state.options.bootstrap) {
        plotStatus_->setText(QString("%1Hessian · %2 · %3 spectra").arg(stopping,rate).arg(locale.toString(static_cast<qulonglong>(spectra))));
        return;
    }
    const auto done=state.finished.load(), requested=state.options.replicas;
    const auto eta=done ? QString("%1 s").arg(std::ceil(elapsed*(requested-done)/done),0,'f',0) : QString("—");
    plotStatus_->setText(QString("%1Bootstrap · fitted %2/%3 · %4 · ETA %5")
                         .arg(stopping).arg(done).arg(requested).arg(rate,eta));
}

void Window::finishUncertainty() {
    auto state=std::exchange(uncertaintyState_,{});
    if (!state)
        return;
    uncertaintyTimer_->stop();
    running_=false;
    lockAnalysisEditors(false);
    simulateAction_->setEnabled(true);
    startFitAction_->setEnabled(true);
    uncertaintyAction_->setEnabled(true);
    stopCalculationAction_->setEnabled(false);
    if (!state->failure.isEmpty()) {
        plotStatus_->setText("Uncertainty analysis failed");
        error(state->failure);
    } else if (state->report) {
        uncertaintyReport_=std::move(state->report);
        for (const auto &warning:uncertaintyReport_->warnings)
            appendLog("Warning",warning);
        saveUncertaintyReport(project_,*uncertaintyReport_);
        dirty_=true;
        refreshTitle();
        refreshDepthProfile(readLayers(std::as_const(project_).section({"sample"})));
        uncertaintyReportButton_->setEnabled(true);
        const auto elapsed=std::chrono::duration<double>(Clock::now()-state->started).count();
        plotStatus_->setText(QString("%1 · %2 spectra/s avg · Elapsed %3 s%4").arg(uncertaintyReport_->summary)
            .arg(state->spectra.load()/std::max(.001,elapsed),0,'f',0).arg(elapsed,0,'f',1)
            .arg(uncertaintyReport_->warnings.isEmpty() ? "" : " · See report warnings"));
        appendLog("Info",plotStatus_->text());
    } else {
        plotStatus_->setText("Uncertainty analysis stopped");
        appendLog("Info",plotStatus_->text());
    }
}

bool Window::smokeUncertainty() {
    auto *method=settings_->findChild<QComboBox *>("uncertaintyMethod");
    auto *bootstrap=settings_->findChild<QGroupBox *>("uncertaintyBootstrap");
    if (!method || !bootstrap || bootstrap->isEnabled())
        return false;
    const auto wait=[this] {
        QEventLoop loop;
        const auto connection=connect(&uncertaintyJob_,&QFutureWatcher<void>::finished,&loop,&QEventLoop::quit);
        QTimer::singleShot(15000,&loop,&QEventLoop::quit);
        if (running_)
            loop.exec();
        disconnect(connection);
        return !running_ && uncertaintyReport_ && uncertaintyReportButton_->isEnabled();
    };
    startUncertainty();
    if (!wait() || !uncertaintyReport_->summary.startsWith("Hessian") || uncertaintyReport_->covariance.empty()) {
        qWarning() << "Hessian smoke test:" << plotStatus_->text();
        return false;
    }
    method->setCurrentText("Bootstrap");
    if (!bootstrap->isEnabled())
        return false;
    bootstrap->findChild<QSpinBox *>("n_replicas")->setValue(4);
    bootstrap->findChild<QSpinBox *>("parallel_replica_fits")->setValue(2);
    bootstrap->findChild<QSpinBox *>("max_evals_per_replica")->setValue(24);
    startUncertainty();
    const bool ready=wait() && uncertaintyReport_->summary.contains("4/4 fits included") &&
        !uncertaintyReport_->covariance.empty();
    if (!ready)
        qWarning() << "Bootstrap smoke test:" << plotStatus_->text();
    if (!ready)
        return false;
    QTemporaryDir directory;
    if (!directory.isValid())
        return false;
    auto savedProject=project_;
    const auto path=localPath(directory.filePath("uncertainty.isim"));
    savedProject.save(path);
    const auto restored=readUncertaintyReport(Project::open(path));
    if (!restored || restored->names!=uncertaintyReport_->names ||
        restored->estimate!=uncertaintyReport_->estimate ||
        restored->covariance!=uncertaintyReport_->covariance ||
        restored->confidence!=uncertaintyReport_->confidence ||
        restored->sampleLayers!=uncertaintyReport_->sampleLayers) {
        qWarning() << "Uncertainty report project round trip failed";
        return false;
    }
    SpectrumView profile;
    profile.resize(600,280);
    profile.setDepthProfile(restored->sampleLayers);
    const auto plain=profile.grab().toImage();
    std::vector<SpectrumView::LayerIntervals> intervals(restored->sampleLayers.size());
    intervals.front().emplace(restored->sampleLayers.front().species.front().element,std::pair{.25,.75});
    profile.setDepthProfile(restored->sampleLayers,std::move(intervals));
    if (profile.grab().toImage()==plain) {
        qWarning() << "Depth profile did not render uncertainty bands";
        return false;
    }
    startUncertainty();
    stopCalculationAction_->trigger();
    const bool stopped=wait() && plotStatus_->text().contains("stopped");
    if (!stopped)
        qWarning() << "Uncertainty cancellation smoke test:" << plotStatus_->text();
    return stopped;
}
}
