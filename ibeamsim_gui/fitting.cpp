#include "window.h"
#include "spectrum_rate.h"

#include <ibeamfit/optimizer.h>

#include <QAction>
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QEventLoop>
#include <QFormLayout>
#include <QGroupBox>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QLocale>
#include <QPushButton>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QTableWidget>
#include <QTabWidget>
#include <QTimer>
#include <QVBoxLayout>
#include <QtConcurrent/QtConcurrentRun>

#include <algorithm>
#include <chrono>
#include <charconv>
#include <cmath>
#include <mutex>
#include <thread>

namespace ibeamsim_gui {
namespace {
using namespace std::chrono_literals;
using FitClock=std::chrono::steady_clock;
using ibeamfit::LayerProperty;

enum class BoundStyle { Thickness, Fraction, Energy, Spread, Fwhm, Offset, Linear, Quadratic, Exposure, Geometry, Porosity };
constexpr int valueColumn=2, lowColumn=3, highColumn=4;
constexpr int explicitValueRole=Qt::UserRole+1;
constexpr int parameterEditFlagsRole=Qt::UserRole+2;

struct FitParameter {
    std::string key;
    QString label;
    ibeamfit::Target target;
    double initial;
    BoundStyle style;
    bool adjustable = true;
};

QString precise(double value) { return QString::number(value,'g',16); }

QStringList optimizerChoices(std::string_view key) {
    if (key=="bound_strategy")
        return {"reflect-random","random","periodic","clip","reflect","none"};
    if (key=="reduction_strategy")
        return {"linear","exponential","agsk"};
    if (key=="mutation_strategy")
        return {"best1bin","best1exp","rand1bin","rand1exp","current_to_pbest1bin",
                "current_to_pbest1exp","current_to_pbest_A_1bin","current_to_pbest_A_1exp"};
    if (key=="local_search_algo")
        return {"L_BFGS_B","NelderMead"};
    return {};
}

int optimizerIntegerMinimum(std::string_view key) {
    if (key=="maxiters" || key=="max_restarts")
        return -1;
    if (key=="population_size")
        return 0;
    if (key=="minimum_population_size")
        return 4;
    return 1;
}

std::map<std::string,ibeamfit::OptimizerSetting> optimizerOverrides(const Project &project,
                                                                   const std::string &algorithm) {
    const auto &fitting=project.section({"fitting"});
    const auto saved=fitting["optimizer_settings"][algorithm];
    std::map<std::string,ibeamfit::OptimizerSetting> options;
    for (const auto &[key,setting]:ibeamfit::optimizer_defaults(algorithm)) {
        const auto value=saved[key];
        if (!value)
            continue;
        std::visit([&](const auto &defaultValue) {
            using Value=std::decay_t<decltype(defaultValue)>;
            const auto v=value.value<Value>();
            bool valid=v.has_value();
            if constexpr (std::is_same_v<Value,int>)
                valid=valid && *v>=optimizerIntegerMinimum(key) &&
                    (key!="population_size" || *v==0 ||
                     *v>=((algorithm=="aCMAES" || algorithm=="BipopACMAES") ? 2 : 4));
            if constexpr (std::is_same_v<Value,double>)
                valid=valid && std::isfinite(*v);
            if constexpr (std::is_same_v<Value,std::string>) {
                const auto choices=optimizerChoices(key);
                valid=valid && (choices.isEmpty() || choices.contains(QString::fromStdString(*v)));
            }
            if (!valid)
                throw std::invalid_argument(algorithm+" setting "+key+" has an invalid value");
            options.emplace(key,*v);
        },setting);
    }
    return options;
}

QString fitDuration(double seconds,bool remaining=false) {
    if (!remaining && seconds<60.)
        return QString("%1 s").arg(QLocale().toString(seconds,'f',2));
    const auto whole=static_cast<qint64>(remaining ? std::ceil(seconds) : seconds);
    if (whole<60)
        return QString("%1 s").arg(whole);
    if (whole<3600)
        return QString("%1m %2s").arg(whole/60).arg(whole%60);
    return QString("%1h %2m").arg(whole/3600).arg(whole/60%60);
}

ibeamcore::ParameterBounds defaultBounds(BoundStyle style,double value) {
    const auto relative=[value](double ratio,double floor=0.) {
        const auto span=std::max(std::abs(value)*ratio,floor);
        return ibeamcore::ParameterBounds{std::max(0.,value-span),value+span};
    };
    switch (style) {
    case BoundStyle::Thickness: return relative(.20);
    case BoundStyle::Fraction: return {0.,1.};
    case BoundStyle::Energy: return relative(.05);
    case BoundStyle::Spread: return relative(.01);
    case BoundStyle::Fwhm: return {std::max(0.,value-5.),value+5.};
    case BoundStyle::Offset: {
        const auto span=std::max(std::abs(value)*.2,5.);
        return {value-span,value+span};
    }
    case BoundStyle::Linear: return {std::max(value*.01,value-std::max(value*.2,.01)),
                                     value+std::max(value*.2,.01)};
    case BoundStyle::Quadratic: {
        const auto span=std::max(std::abs(value)*.2,1e-5);
        return {value-span,value+span};
    }
    case BoundStyle::Exposure:
    case BoundStyle::Geometry: return relative(.20,1.);
    case BoundStyle::Porosity: {
        auto bounds=relative(.20,.01);
        bounds.maximum=std::min(bounds.maximum,std::nextafter(1.,0.));
        return bounds;
    }
    }
    throw std::invalid_argument("Unknown default parameter bounds.");
}

std::vector<FitParameter> parametersFor(const ibeamcore::Experiment &experiment) {
    std::vector<FitParameter> rows;
    const auto &label=experiment.setup.measurements.front().label;
    const auto setup=[&](const char *id,const char *name,ibeamcore::ParameterTarget target,
                        BoundStyle style) {
        const auto initial=ibeamcore::read_parameter(experiment,target);
        rows.push_back({id,QString::fromUtf8(name),std::move(target),initial,style});
    };
    setup("energy_kev","Beam energy",ibeamcore::BeamEnergy{label},BoundStyle::Energy);
    setup("energy_spread_fwhm_kev","Beam spread",ibeamcore::BeamSpread{label},BoundStyle::Spread);
    setup("resolution_fwhm_kev","FWHM",ibeamcore::DetectorResolution{label},BoundStyle::Fwhm);
    setup("offset_kev","Cal. offset",ibeamcore::CalibrationOffset{label},BoundStyle::Offset);
    setup("linear_kev_per_channel","Cal. linear",ibeamcore::CalibrationLinear{label},BoundStyle::Linear);
    setup("quadratic_kev_per_channel2","Cal. quadratic",ibeamcore::CalibrationQuadratic{label},BoundStyle::Quadratic);
    setup("particles_sr","Particles·sr",ibeamcore::ParticlesSr{label},BoundStyle::Exposure);
    for (std::size_t i=0;i<experiment.sample.layers.size();++i) {
        const auto &layer=experiment.sample.layers[i];
        const auto prefix="layer."+std::to_string(i+1)+".";
        const auto name=QString("Layer %1 · ").arg(i+1);
        rows.push_back({prefix+"thickness",name+"Thickness",ibeamcore::ParameterTarget{ibeamcore::LayerThickness{i}},
                        layer.thickness,BoundStyle::Thickness});
        for (const auto &species:layer.species)
            rows.push_back({prefix+species.element,name+QString::fromStdString(species.element),
                            ibeamcore::ParameterTarget{ibeamcore::SpeciesConcentration{i,species.element}},
                            species.concentration,BoundStyle::Fraction,layer.species.size()>1});
        if (layer.roughness>0.)
            rows.push_back({prefix+"roughness",name+"Roughness",ibeamfit::LayerPropertyTarget{i,LayerProperty::Roughness},
                            layer.roughness,BoundStyle::Geometry});
        if (layer.porosityFraction>0.) {
            rows.push_back({prefix+"porosity",name+"Porosity",ibeamfit::LayerPropertyTarget{i,LayerProperty::PorosityFraction},
                            layer.porosityFraction,BoundStyle::Porosity});
            rows.push_back({prefix+"pore_diameter",name+"Pore diameter",ibeamfit::LayerPropertyTarget{i,LayerProperty::PoreDiameter},
                            layer.poreDiameter,BoundStyle::Geometry});
        }
    }
    return rows;
}

ibeamfit::Loss regionLoss(const QString &name) {
    if (name=="Neyman") return ibeamfit::Loss::Neyman;
    if (name=="Poisson") return ibeamfit::Loss::Poisson;
    if (name=="NLL") return ibeamfit::Loss::Gaussian;
    if (name=="MSE") return ibeamfit::Loss::Mse;
    throw std::invalid_argument("Unknown ROI loss");
}

QString lossFormula(const QString &name) {
    const QString symbols="d = observed counts, t = predicted counts.\n";
    switch (regionLoss(name)) {
    case ibeamfit::Loss::Neyman:
        return symbols+"χ² = ∑ (d − t)² / max(d, 1)";
    case ibeamfit::Loss::Poisson:
        return symbols+"χ² = 2∑ [t − d + d ln(max(d, 1) / max(t, 1))]";
    case ibeamfit::Loss::Gaussian:
        return symbols+"NLL = ∑ [(d − t)² / T + ln(T / M) − (m − d)² / M]\n"
            "T = max(t, 1), m = √(¼ + d²) − ½, M = max(m, 1)";
    case ibeamfit::Loss::Mse:
        return symbols+"MSE = ∑ (d − t)²";
    default:
        return {};
    }
}

std::vector<ibeamfit::Region> fitRegions(const toml::table &settings,std::size_t channels) {
    std::vector<ibeamfit::Region> regions;
    if (const auto *configured=settings["regions"].as_array())
        for (const auto &entry:*configured) {
            const auto *row=entry.as_table();
            if (!row)
                throw std::invalid_argument("Invalid channel region.");
            const auto low=static_cast<std::size_t>((*row)["low"].value_or<std::int64_t>(0));
            const auto high=static_cast<std::size_t>((*row)["high"].value_or(static_cast<std::int64_t>(channels-1)));
            const auto weight=(*row)["weight"].value_or(1.);
            if (low>high || high>=channels || !std::isfinite(weight) || weight<0.)
                throw std::invalid_argument("Check the channel limits and weight of each ROI.");
            regions.push_back({low,high+1,weight,
                regionLoss(QString::fromStdString((*row)["loss"].value_or(std::string("Neyman"))))});
        }
    if (regions.empty())
        regions.push_back({0,channels,1.,ibeamfit::Loss::Neyman});
    std::sort(regions.begin(),regions.end(),[](const auto &a,const auto &b){return a.start<b.start;});
    for (std::size_t i=1;i<regions.size();++i)
        if (regions[i].start<regions[i-1].stop)
            throw std::invalid_argument("Channel regions overlap.");
    if (std::none_of(regions.begin(),regions.end(),[](const auto &r){return r.weight>0.;}))
        throw std::invalid_argument("Give at least one channel region a positive weight.");
    return regions;
}

QTableWidget *makeTable(const QStringList &labels) {
    auto *table=new QTableWidget(0,labels.size());
    table->setHorizontalHeaderLabels(labels);
    table->verticalHeader()->hide();
    table->setSelectionBehavior(QAbstractItemView::SelectRows);
    table->setAlternatingRowColors(true);
    table->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    return table;
}

double readNumber(const QTableWidget &table,int row,int column,const char *message) {
    bool ok=false;
    const auto *item=table.item(row,column);
    const auto value=item ? item->text().toDouble(&ok) : 0.;
    if (!ok || !std::isfinite(value))
        throw std::invalid_argument(message);
    return value;
}

} // namespace

struct Window::FitState {
    explicit FitState(std::size_t limit) : budget(limit) {}
    std::atomic_bool stop{false};
    std::atomic_bool captureElements{false};
    const std::size_t budget;
    const FitClock::time_point started=FitClock::now();
    std::mutex mutex;
    SpectrumRate spectrumRate;
    std::size_t loggedInvalid=0;
    QStringList warnings;
    std::optional<ibeamfit::Result> best;
    ibeamfit::Progress progress;
    std::optional<FitClock::time_point> completed;
    QString error;
    QString elementalError;
};

QWidget *Window::buildFitting() {
    auto *scroll=new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    auto *page=new QWidget;
    auto *layout=new QVBoxLayout(page);
    scroll->setWidget(page);
    const auto &settings=std::as_const(project_).section({"fitting"});

    auto *optimizerGroup=new QGroupBox("Fit execution");
    auto *form=new QFormLayout(optimizerGroup);
    fitOptimizer_=new QComboBox;
    for (const auto algorithm:ibeamfit::optimizer_algorithms()) {
        const auto name=QString::fromStdString(std::string(algorithm));
        fitOptimizer_->addItem(name,name);
    }
    fitOptimizer_->setCurrentIndex(std::max(0,fitOptimizer_->findData(
        QString::fromStdString(settings["optimizer"].value_or(std::string("ARRDE"))))));
    fitBudget_=new QSpinBox;
    fitBudget_->setRange(1,std::numeric_limits<int>::max());
    fitBudget_->setValue(static_cast<int>(std::clamp(settings["max_evals"].value_or<std::int64_t>(10000),std::int64_t{1},
                                                   std::int64_t{std::numeric_limits<int>::max()})));
    form->addRow("Algorithm",fitOptimizer_);
    form->addRow("Max evaluations",fitBudget_);
    fitWorkers_=new QSpinBox;
    const auto available=static_cast<int>(std::max(1u,std::thread::hardware_concurrency()));
    fitWorkers_->setRange(1,available);
    fitWorkers_->setValue(static_cast<int>(std::clamp(settings["n_threads"].value_or<std::int64_t>(1),
                                                     std::int64_t{1},std::int64_t{available})));
    fitWorkers_->setToolTip("Maximum number of native workers for evaluating candidates in a batch.");
    form->addRow("N_threads",fitWorkers_);
    layout->addWidget(optimizerGroup);

    auto *regionsGroup=new QGroupBox("Channel regions");
    auto *regionsLayout=new QVBoxLayout(regionsGroup);
    fitRegions_=makeTable({"Low","High","Weight","χ² type"});
    fitRegions_->setMinimumHeight(105);
    fitRegions_->setMaximumHeight(145);
    regionsLayout->addWidget(fitRegions_);
    const auto store=[this] {
        dirty_=true;
        refreshTitle();
        try { storeFittingSettings(); }
        catch (const std::invalid_argument &) {
            // Save and Start fit report incomplete or invalid table entries.
            plot_->setFitScore("χ² unavailable (check ROIs)");
            return;
        }
        plot_->setFitScore(simulationFitScore());
    };
    const auto append=[this,store](std::int64_t low,std::int64_t high,double weight,const std::string &loss) {
        const QSignalBlocker block(fitRegions_);
        const auto row=fitRegions_->rowCount();
        fitRegions_->insertRow(row);
        fitRegions_->setItem(row,0,new QTableWidgetItem(QString::number(low)));
        auto *upper=new QTableWidgetItem(high>=0 ? QString::number(high) : "Last channel");
        upper->setData(explicitValueRole,high>=0);
        fitRegions_->setItem(row,1,upper);
        fitRegions_->setItem(row,2,new QTableWidgetItem(precise(weight)));
        auto *choice=new QComboBox;
        choice->addItems({"Neyman","Poisson","NLL","MSE"});
        choice->setCurrentText(QString::fromStdString(loss));
        choice->setToolTip(lossFormula(choice->currentText()));
        fitRegions_->setCellWidget(row,3,choice);
        connect(choice,&QComboBox::currentTextChanged,this,[choice,store](const QString &name) {
            choice->setToolTip(lossFormula(name));
            store();
        });
    };
    if (const auto *regions=settings["regions"].as_array())
        for (const auto &region:*regions)
            if (const auto *row=region.as_table())
                append((*row)["low"].value_or<std::int64_t>(0),(*row)["high"].value_or<std::int64_t>(-1),
                       (*row)["weight"].value_or(1.),(*row)["loss"].value_or(std::string("Neyman")));
    if (fitRegions_->rowCount()==0)
        append(0,-1,1.,"Neyman");
    refreshDefaultFitRegion();
    auto *roiButtons=new QHBoxLayout;
    auto *add=new QPushButton("Add region");
    auto *remove=new QPushButton("Remove region");
    roiButtons->addWidget(add);
    roiButtons->addWidget(remove);
    roiButtons->addStretch();
    regionsLayout->addLayout(roiButtons);
    connect(add,&QPushButton::clicked,this,[this,append,store] {
        const auto measured=curves_.find("Experimental");
        const auto size=measured==curves_.end() ? 0 : measured->second.size();
        append(0,size ? static_cast<std::int64_t>(size-1) : -1,1.,"Neyman");
        fitRegions_->setCurrentCell(fitRegions_->rowCount()-1,0);
        store();
    });
    connect(remove,&QPushButton::clicked,this,[this,append,store] {
        if (fitRegions_->currentRow()>=0) {
            fitRegions_->removeRow(fitRegions_->currentRow());
            if (fitRegions_->rowCount()==0) {
                append(0,-1,1.,"Neyman");
                refreshDefaultFitRegion();
            }
            store();
        }
    });
    layout->addWidget(regionsGroup);

    auto *boundsGroup=new QGroupBox("Parameters (0 free, 0 fixed)");
    fitParametersGroup_=boundsGroup;
    auto *boundsLayout=new QVBoxLayout(boundsGroup);
    fitParameters_=makeTable({"Parameter","Fit?","Value","Low","High"});
    fitParameters_->setMinimumHeight(270);
    fitParameters_->horizontalHeader()->setSectionResizeMode(QHeaderView::Interactive);
    fitParameters_->setColumnWidth(0,120);
    fitParameters_->setColumnWidth(1,43);
    fitParameters_->horizontalHeaderItem(1)->setToolTip("Click to select all adjustable parameters or clear them when all are selected.");
    auto *parameterHeader=fitParameters_->horizontalHeader();
    parameterHeader->setSectionsClickable(true);
    connect(parameterHeader,&QHeaderView::sectionClicked,this,[this,store](int column) {
        if (column!=1 || fitState_ || uncertaintyState_)
            return;
        std::vector<QTableWidgetItem *> adjustable;
        for (int row=0; row<fitParameters_->rowCount(); ++row) {
            auto *item=fitParameters_->item(row,1);
            if (item && item->flags().testFlag(Qt::ItemIsEnabled) &&
                item->flags().testFlag(Qt::ItemIsUserCheckable))
                adjustable.push_back(item);
        }
        if (adjustable.empty())
            return;
        const bool allChecked=std::all_of(adjustable.begin(),adjustable.end(),
            [](const auto *item) { return item->checkState()==Qt::Checked; });
        {
            const QSignalBlocker block(fitParameters_);
            for (auto *item : adjustable)
                item->setCheckState(allChecked ? Qt::Unchecked : Qt::Checked);
        }
        updateFreeParameterCount();
        store();
    });
    for (const int column:{valueColumn,lowColumn,highColumn})
        fitParameters_->setColumnWidth(column,65);
    fitParameters_->horizontalHeaderItem(valueColumn)->setToolTip(
        "Initial guess for fitted parameters. The value is held fixed when Fit? is unchecked.");
    boundsLayout->addWidget(fitParameters_);
    layout->addWidget(boundsGroup,1);
    connect(fitRegions_,&QTableWidget::itemChanged,this,[this,store](QTableWidgetItem *item) {
        if (item->column()==1) {
            const QSignalBlocker block(fitRegions_);
            item->setData(explicitValueRole,true);
        }
        store();
    });
    connect(fitParameters_,&QTableWidget::itemChanged,this,[this,store](QTableWidgetItem *item) {
        if (fitState_ || uncertaintyState_)
            return;
        if (item->column()>=valueColumn) {
            const QSignalBlocker block(fitParameters_);
            item->setData(explicitValueRole,true);
            if (item->column()==valueColumn) {
                bool ok=false;
                const double value=item->text().toDouble(&ok);
                if (ok && std::isfinite(value)) {
                    const auto style=static_cast<BoundStyle>(fitParameters_->item(item->row(),0)->data(explicitValueRole).toInt());
                    const auto bounds=defaultBounds(style,value);
                    for (const auto &[column,limit]:{std::pair{lowColumn,bounds.minimum},
                                                     std::pair{highColumn,bounds.maximum}}) {
                        auto *bound=fitParameters_->item(item->row(),column);
                        if (!bound->data(explicitValueRole).toBool())
                            bound->setText(precise(limit));
                    }
                }
            }
        }
        updateFreeParameterCount();
        store();
        if (item->column()!=valueColumn)
            return;
        const auto key=fitParameters_->item(item->row(),0)->data(Qt::UserRole).toString().toStdString();
        if (!key.starts_with("layer.")) {
            bool ok=false;
            const double value=item->text().toDouble(&ok);
            if (ok && std::isfinite(value)) {
                updateFitSetupValue(key,value);
                changed();
            }
            return;
        }
        try {
            if (!syncFitLayers())
                plotStatus_->setText(QStringLiteral("Layer fractions must sum to 1 \u00B7 Start fit to rescale"));
        } catch (const std::invalid_argument &exception) {
            plotStatus_->setText(QString::fromUtf8(exception.what()));
        }
    });
    connect(fitOptimizer_,&QComboBox::currentIndexChanged,this,store);
    connect(fitBudget_,&QSpinBox::valueChanged,this,store);
    connect(fitWorkers_,&QSpinBox::valueChanged,this,store);
    return scroll;
}

void Window::refreshDefaultFitRegion() {
    if (!fitRegions_)
        return;
    std::size_t channels=0;
    for (const auto *name:{"Experimental","Simulated"})
        if (const auto spectrum=curves_.find(name);spectrum!=curves_.end() && !spectrum->second.empty()) {
            channels=spectrum->second.size();
            break;
        }
    const QSignalBlocker block(fitRegions_);
    for (int i=0;i<fitRegions_->rowCount();++i)
        if (auto *upper=fitRegions_->item(i,1);!upper->data(explicitValueRole).toBool())
            upper->setText(channels ? QString::number(channels-1) : "Last channel");
}

void Window::updateFitSetupValue(std::string_view key,double value) {
    auto &section=key=="energy_kev" || key=="energy_spread_fwhm_kev"
        ? project_.section({"setup","beam"})
        : key=="resolution_fwhm_kev" ? project_.section({"setup","detector"})
        : key=="particles_sr" ? project_.section({"setup","acquisition"})
        : project_.section({"setup","detector","calibration"});
    section.insert_or_assign(key,value);
    if (key=="particles_sr")
        section.erase("incident_particles");
    const auto setupKey=QString::fromUtf8(key.data(),static_cast<qsizetype>(key.size()));
    for (auto *field:settings_->widget(0)->findChildren<QLineEdit *>())
        if (field->property("setupKey").toString()==setupKey) {
            field->setText(precise(value));
            field->setProperty("invalidField",false);
            field->setStyleSheet({});
            break;
        }
}

void Window::setFitParametersReadOnly(bool readOnly) {
    if (!fitParameters_)
        return;
    const QSignalBlocker block(fitParameters_);
    for (int row=0; row<fitParameters_->rowCount(); ++row)
        for (int column=0; column<fitParameters_->columnCount(); ++column) {
            auto *item=fitParameters_->item(row,column);
            const auto saved=item->data(parameterEditFlagsRole);
            if (readOnly && !saved.isValid()) {
                item->setData(parameterEditFlagsRole,item->flags().toInt());
                item->setFlags(item->flags() & ~(Qt::ItemIsEditable | Qt::ItemIsUserCheckable));
            } else if (!readOnly && saved.isValid()) {
                item->setFlags(Qt::ItemFlags::fromInt(saved.toInt()));
                item->setData(parameterEditFlagsRole,{});
            }
        }
}

void Window::refreshFitParameters() {
    if (!fitParameters_)
        return;
    const QSignalBlocker block(fitParameters_);
    fitParameters_->setRowCount(0);
    std::vector<FitParameter> rows;
    try {
        rows=parametersFor(project_.experiment());
    } catch (const std::exception &) {
        updateFreeParameterCount();
        return;
    }
    const auto saved=std::as_const(project_).section({"fitting"})["parameters"];
    for (const auto &row:rows) {
        const auto index=fitParameters_->rowCount();
        fitParameters_->insertRow(index);
        auto *label=new QTableWidgetItem(row.label);
        label->setFlags(label->flags() & ~Qt::ItemIsEditable);
        label->setData(Qt::UserRole,QString::fromStdString(row.key));
        label->setData(explicitValueRole,static_cast<int>(row.style));
        label->setToolTip(row.label+" · Current value "+precise(row.initial));
        fitParameters_->setItem(index,0,label);
        const auto stored=saved[row.key];
        auto *enabled=new QTableWidgetItem;
        enabled->setFlags(Qt::ItemIsSelectable|Qt::ItemIsUserCheckable|
                          (row.adjustable ? Qt::ItemIsEnabled : Qt::NoItemFlags));
        enabled->setCheckState(row.adjustable && stored["fit"].value_or(false) ? Qt::Checked : Qt::Unchecked);
        fitParameters_->setItem(index,1,enabled);
        const bool layer=row.key.starts_with("layer.");
        const auto initial=layer ? stored["value"].value_or(row.initial) : row.initial;
        const auto defaults=defaultBounds(row.style,initial);
        const auto add=[&](int column,const char *key,double fallback) {
            auto *item=new QTableWidgetItem(precise(stored[key].value_or(fallback)));
            item->setData(explicitValueRole,stored[key].is_value());
            fitParameters_->setItem(index,column,item);
        };
        auto *value=new QTableWidgetItem(precise(initial));
        value->setData(explicitValueRole,layer && stored["value"].is_value());
        fitParameters_->setItem(index,valueColumn,value);
        add(lowColumn,"low",defaults.minimum);
        add(highColumn,"high",defaults.maximum);
    }
    if (fitState_ || uncertaintyState_)
        setFitParametersReadOnly(true);
    updateFreeParameterCount();
}

bool Window::syncFitLayers(bool rescale) {
    auto experiment=project_.experiment();
    const auto previous=experiment.sample.layers;
    const auto parameters=parametersFor(experiment);
    if (parameters.size()!=static_cast<std::size_t>(fitParameters_->rowCount()))
        throw std::invalid_argument("The fitting table is out of sync with the sample.");
    std::vector<std::pair<ibeamcore::SpeciesConcentration,int>> fractions;
    for (int i=0;i<fitParameters_->rowCount();++i) {
        const auto &parameter=parameters[static_cast<std::size_t>(i)];
        if (!parameter.key.starts_with("layer."))
            continue;
        const bool edited=fitParameters_->item(i,valueColumn)->data(explicitValueRole).toBool();
        if (const auto *target=std::get_if<ibeamcore::ParameterTarget>(&parameter.target)) {
            if (edited)
                ibeamcore::write_parameter(experiment,*target,
                    readNumber(*fitParameters_,i,valueColumn,"Enter numeric layer parameter values."));
            if (const auto *species=std::get_if<ibeamcore::SpeciesConcentration>(target))
                fractions.emplace_back(*species,i);
        } else if (edited) {
            const auto property=std::get<ibeamfit::LayerPropertyTarget>(parameter.target);
            auto &layer=experiment.sample.layers.at(property.layer);
            const auto value=readNumber(*fitParameters_,i,valueColumn,"Enter numeric layer parameter values.");
            switch (property.property) {
            case LayerProperty::Roughness: layer.roughness=value; break;
            case LayerProperty::PorosityFraction: layer.porosityFraction=value; break;
            case LayerProperty::PoreDiameter: layer.poreDiameter=value; break;
            }
        }
    }
    bool normalized=false;
    for (std::size_t i=0;i<experiment.sample.layers.size();++i) {
        auto &layer=experiment.sample.layers[i];
        double sum=0.;
        for (const auto &species:layer.species) {
            if (species.concentration<0.)
                throw std::invalid_argument("Layer "+std::to_string(i+1)+" has a negative atomic fraction.");
            sum+=species.concentration;
        }
        if (std::abs(sum-1.)<=1e-6)
            continue;
        if (!rescale)
            return false;
        if (!std::isfinite(sum) || sum<=0.)
            throw std::invalid_argument("Layer "+std::to_string(i+1)+" needs at least one positive fraction to rescale.");
        for (auto &species:layer.species)
            species.concentration/=sum;
        normalized=true;
    }
    experiment.sample.validate();
    if (normalized) {
        const QSignalBlocker block(fitParameters_);
        for (const auto &[target,row]:fractions)
            fitParameters_->item(row,valueColumn)->setText(
                precise(ibeamcore::read_parameter(experiment,ibeamcore::ParameterTarget{target})));
    }
    if (previous!=experiment.sample.layers) {
        toml::array rows;
        for (const auto &layer:experiment.sample.layers)
            rows.push_back(encodeLayer(layer));
        project_.section({"sample"}).insert_or_assign("layers",std::move(rows));
        refreshLayers(layerList_->currentRow(),parametersFor(experiment).size()!=parameters.size());
        changed(normalized ? "Layer fractions rescaled" : "Sample updated from fitting parameters");
    } else if (normalized) {
        plotStatus_->setText("Layer fractions rescaled");
    }
    return true;
}

void Window::clearLayerFitValues(int layer) {
    auto *fitting=project_.document["fitting"].as_table();
    auto *parameters=fitting ? (*fitting)["parameters"].as_table() : nullptr;
    if (!parameters)
        return;
    const auto prefix=layer<0 ? std::string("layer.") : "layer."+std::to_string(layer+1)+".";
    for (auto &[key,value]:*parameters)
        if (key.str().starts_with(prefix))
            if (auto *row=value.as_table())
                row->erase("value");
}

void Window::updateFreeParameterCount() {
    int selected=0;
    const int rows=fitParameters_->rowCount();
    for (int i=0;i<rows;++i)
        if (fitParameters_->item(i,1)->checkState()==Qt::Checked)
            ++selected;
    fitParametersGroup_->setTitle(QString("Parameters (%1 free, %2 fixed)").arg(selected).arg(rows-selected));
}

void Window::remapFitLayers(int row,int shift) {
    auto *fit=project_.document["fitting"].as_table();
    auto *parameters=fit ? (*fit)["parameters"].as_table() : nullptr;
    if (!parameters)
        return;
    toml::table remapped;
    for (const auto &[key,value]:*parameters) {
        const auto text=key.str();
        const auto dot=text.find('.',6);
        int layer=0;
        if (!text.starts_with("layer.") || dot==std::string_view::npos ||
            std::from_chars(text.data()+6,text.data()+dot,layer).ptr!=text.data()+dot || layer<=0) {
            remapped.insert(text,value);
            continue;
        }
        const int index=layer-1;
        if (shift<0 && index==row)
            continue;
        if (shift!=0 && index>=row)
            layer+=shift;
        else if (shift==0 && (index==row || index==row+1))
            layer=index==row ? layer+1 : layer-1;
        remapped.insert("layer."+std::to_string(layer)+std::string(text.substr(dot)),value);
    }
    *parameters=std::move(remapped);
}

QWidget *Window::buildOptimizerSettings() {
    auto *scroll=new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    auto *page=new QWidget;
    auto *layout=new QVBoxLayout(page);
    scroll->setWidget(page);
    for (const auto solver:ibeamfit::optimizer_algorithms()) {
        const std::string algorithm(solver);
        auto *group=new QGroupBox(QString::fromStdString(algorithm));
        auto *form=new QFormLayout(group);
        form->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
        layout->addWidget(group);
        const auto saved=std::as_const(project_).section({"fitting"})["optimizer_settings"][algorithm];
        for (const auto &[key,setting]:ibeamfit::optimizer_defaults(algorithm)) {
            const auto store=[this,algorithm,key](const auto &value,const auto &defaultValue) {
                auto &fitting=project_.section({"fitting"});
                if (value==defaultValue) {
                    if (auto *all=fitting["optimizer_settings"].as_table())
                        if (auto *overrides=(*all)[algorithm].as_table()) {
                            overrides->erase(key);
                            if (overrides->empty())
                                all->erase(algorithm);
                            if (all->empty())
                                fitting.erase("optimizer_settings");
                        }
                } else {
                    project_.section({"fitting","optimizer_settings",algorithm}).insert_or_assign(key,value);
                }
                dirty_=true;
                refreshTitle();
            };
            const auto label=QString::fromStdString(key);
            std::visit([&](const auto &defaultValue) {
                using Value=std::decay_t<decltype(defaultValue)>;
                const auto initial=saved[key].value_or(defaultValue);
                if constexpr (std::is_same_v<Value,bool>) {
                    auto *editor=new QCheckBox;
                    editor->setChecked(initial);
                    form->addRow(label,editor);
                    connect(editor,&QCheckBox::toggled,this,[store,defaultValue](bool value) {
                        store(value,defaultValue);
                    });
                } else if constexpr (std::is_same_v<Value,int>) {
                    auto *editor=new QSpinBox;
                    editor->setRange(optimizerIntegerMinimum(key),std::numeric_limits<int>::max());
                    editor->setValue(initial);
                    form->addRow(label,editor);
                    connect(editor,&QSpinBox::valueChanged,this,[store,defaultValue](int value) {
                        store(value,defaultValue);
                    });
                } else if constexpr (std::is_same_v<Value,double>) {
                    auto *editor=new QLineEdit(precise(initial));
                    editor->setObjectName(QString::fromStdString("optimizer."+algorithm+"."+key));
                    editor->setProperty("configField",true);
                    form->addRow(label,editor);
                    connect(editor,&QLineEdit::textChanged,this,[editor,store,defaultValue](const QString &text) {
                        bool valid=false;
                        const auto value=text.trimmed().toDouble(&valid);
                        valid=valid && std::isfinite(value);
                        editor->setProperty("invalidField",!valid);
                        editor->setStyleSheet(valid ? "" : "border: 1px solid #b43e43;");
                        if (valid)
                            store(value,defaultValue);
                    });
                } else {
                    auto *editor=new QComboBox;
                    auto choices=optimizerChoices(key);
                    const auto value=QString::fromStdString(initial);
                    if (!choices.contains(value))
                        choices.append(value);
                    editor->addItems(choices);
                    editor->setCurrentText(value);
                    form->addRow(label,editor);
                    connect(editor,&QComboBox::currentTextChanged,this,[store,defaultValue](const QString &value) {
                        store(value.toStdString(),defaultValue);
                    });
                }
            },setting);
        }
    }
    layout->addStretch();
    return scroll;
}

void Window::storeFittingSettings() {
    auto &saved=project_.section({"fitting"});
    toml::array regions;
    for (int i=0;i<fitRegions_->rowCount();++i) {
        bool validLow=false,validHigh=false;
        const auto low=fitRegions_->item(i,0)->text().toLongLong(&validLow);
        const auto *upper=fitRegions_->item(i,1);
        const bool explicitHigh=upper->data(explicitValueRole).toBool();
        const auto high=upper->text().toLongLong(&validHigh);
        if (!validLow || low<0 || low>=std::numeric_limits<int>::max() ||
            (explicitHigh && (!validHigh || high<low || high>=std::numeric_limits<int>::max())))
            throw std::invalid_argument("ROI limits must be nonnegative integers with High ≥ Low.");
        const auto weight=readNumber(*fitRegions_,i,2,"Enter a numeric ROI weight.");
        if (weight<0.)
            throw std::invalid_argument("ROI weights must be nonnegative.");
        const auto *loss=qobject_cast<QComboBox *>(fitRegions_->cellWidget(i,3));
        toml::table row{{"low",low},{"weight",weight},{"loss",loss->currentText().toStdString()}};
        if (explicitHigh)
            row.insert("high",high);
        regions.push_back(std::move(row));
    }
    toml::table parameters;
    for (int i=0;i<fitParameters_->rowCount();++i) {
        const auto initial=readNumber(*fitParameters_,i,valueColumn,"Enter numeric initial guesses.");
        const auto low=readNumber(*fitParameters_,i,lowColumn,"Enter numeric parameter bounds.");
        const auto high=readNumber(*fitParameters_,i,highColumn,"Enter numeric parameter bounds.");
        const bool fit=fitParameters_->item(i,1)->checkState()==Qt::Checked;
        if (high<low || (fit && high==low))
            throw std::invalid_argument("Fitted parameters require Low < High.");
        toml::table row{{"fit",fit}};
        const auto key=fitParameters_->item(i,0)->data(Qt::UserRole).toString().toStdString();
        if (key.starts_with("layer.") && fitParameters_->item(i,valueColumn)->data(explicitValueRole).toBool())
            row.insert("value",initial);
        if (fitParameters_->item(i,lowColumn)->data(explicitValueRole).toBool())
            row.insert("low",low);
        if (fitParameters_->item(i,highColumn)->data(explicitValueRole).toBool())
            row.insert("high",high);
        parameters.insert(key,std::move(row));
    }
    saved.insert_or_assign("optimizer",fitOptimizer_->currentData().toString().toStdString());
    saved.insert_or_assign("max_evals",fitBudget_->value());
    saved.insert_or_assign("n_threads",fitWorkers_->value());
    saved.insert_or_assign("regions",std::move(regions));
    saved.insert_or_assign("parameters",std::move(parameters));
}

std::pair<ibeamfit::Problem,ibeamcore::Experiment> Window::makeFitProblem(bool atCurrentValues) const {
    const auto measured=curves_.find("Experimental");
    if (measured==curves_.end() || measured->second.empty())
        throw std::invalid_argument("Load an experimental spectrum first.");
    auto experiment=project_.experiment();
    const auto parameters=parametersFor(experiment);
    const auto &measurement=experiment.setup.measurements.front();
    const auto &settings=std::as_const(project_).section({"fitting"});
    ibeamfit::Problem problem;
    problem.data.spectra={{measurement.label,measured->second,{},{},{}}};
    problem.loss=ibeamfit::Loss::Neyman;
    problem.missing_prediction=ibeamfit::MissingPrediction::Zero;

    problem.selections.push_back({measurement.label,1.,fitRegions(settings,measured->second.size())});
    std::map<std::size_t,ibeamfit::Composition> groups;
    for (const auto &parameter:parameters) {
        const auto stored=settings["parameters"][parameter.key];
        const auto vary=stored["fit"].value_or(false);
        const bool layer=parameter.key.starts_with("layer.");
        if (!vary && (!layer || !stored["value"].is_value()))
            continue;
        const auto initial=atCurrentValues || !layer ? parameter.initial : stored["value"].value_or(parameter.initial);
        const auto defaults=defaultBounds(parameter.style,initial);
        const ibeamcore::ParameterBounds bounds{stored["low"].value_or(defaults.minimum),
                                               stored["high"].value_or(defaults.maximum)};
        if (vary && !bounds.contains(initial))
            throw std::invalid_argument(parameter.label.toStdString()+" initial guess is outside its fit bounds.");
        if (const auto *target=std::get_if<ibeamcore::ParameterTarget>(&parameter.target)) {
            ibeamcore::write_parameter(experiment,*target,initial);
            if (const auto *species=std::get_if<ibeamcore::SpeciesConcentration>(target);vary && species) {
                auto &group=groups[species->layer];
                group.layer=species->layer;
                group.elements.push_back(species->element);
                group.bounds.push_back(bounds);
                continue;
            }
        } else if (const auto *target=std::get_if<ibeamfit::LayerPropertyTarget>(&parameter.target)) {
            auto &layer=experiment.sample.layers.at(target->layer);
            switch (target->property) {
            case LayerProperty::Roughness: layer.roughness=initial; break;
            case LayerProperty::PorosityFraction: layer.porosityFraction=initial; break;
            case LayerProperty::PoreDiameter: layer.poreDiameter=initial; break;
            }
        }
        if (vary)
            problem.parameters.push_back({parameter.label.toStdString(),parameter.target,bounds,{},{}});
    }
    for (auto &[layer,group]:groups) {
        if (group.elements.size()<2)
            throw std::invalid_argument("Select at least two fractions in layer "+std::to_string(layer+1)+
                                        " so that the fitted fractions can sum to one.");
        group.name_prefix="Layer "+std::to_string(layer+1);
        problem.compositions.push_back(std::move(group));
    }
    if (problem.parameters.empty() && problem.compositions.empty())
        throw std::invalid_argument("Select at least one parameter to fit.");
    experiment.validate();
    problem.data.setup=experiment.setup;
    problem.initial_sample=experiment.sample;
    return {std::move(problem),std::move(experiment)};
}

ibeamfit::Options Window::makeOptimizerOptions(const std::string &algorithm) const {
    ibeamfit::Options options;
    options.algorithm=algorithm;
    options.settings=optimizerOverrides(project_,algorithm);
    options.record_history=false;
    return options;
}

void Window::startFit() {
    if (running_)
        return;
    if (auto *editor=QApplication::focusWidget())
        editor->clearFocus();
    if (!validFields())
        return;
    try {
        storeFittingSettings();
        const auto measured=curves_.find("Experimental");
        if (measured==curves_.end() || measured->second.empty())
            throw std::invalid_argument("Load an experimental spectrum before fitting.");
        if (!syncFitLayers()) {
            QMessageBox box(QMessageBox::Question,"Rescale layer fractions?",
                "The edited atomic fractions do not sum to one. Rescaling adjusts all fractions in each affected layer, including fixed fractions.",
                QMessageBox::Cancel,this);
            auto *rescale=box.addButton("Rescale and fit",QMessageBox::AcceptRole);
            box.exec();
            if (box.clickedButton()!=rescale)
                return;
            syncFitLayers(true);
            storeFittingSettings();
        }
        auto [problem,experiment]=makeFitProblem(false);
        double maximumBeamEnergy=experiment.setup.measurements.front().beam.energy;
        for (const auto &parameter:problem.parameters)
            if (const auto *target=std::get_if<ibeamcore::ParameterTarget>(&parameter.target);
                target && std::holds_alternative<ibeamcore::BeamEnergy>(*target))
                maximumBeamEnergy=std::max(maximumBeamEnergy,parameter.bounds.maximum);
        auto snapshot=project_;

        auto options=makeOptimizerOptions(fitOptimizer_->currentData().toString().toStdString());
        options.max_evaluations=fitBudget_->value();
        const auto workers=static_cast<std::size_t>(fitWorkers_->value());
        auto state=std::make_shared<FitState>(options.max_evaluations);
        state->captureElements=elements_->isChecked();
        fitState_=state;
        appendLog("Info","Fit started");
        running_=true;
        simulateAction_->setEnabled(false);
        startFitAction_->setEnabled(false);
        uncertaintyAction_->setEnabled(false);
        stopCalculationAction_->setEnabled(true);
        lockAnalysisEditors(true);
        plotWarnings_->hide();
        simulationWarnings_.clear();
        std::erase_if(curves_,[](const auto &entry){return entry.first.ends_with("-Contribution");});
        refreshPlot();
        plotStatus_->setText("Fitting… · Rate — · ETA —");
        plotStatus_->setToolTip("ETA estimates time to the evaluation limit. The optimizer may converge sooner.");
        if (!fitTimer_) {
            fitTimer_=new QTimer(this);
            fitTimer_->setTimerType(Qt::PreciseTimer);
            fitTimer_->setInterval(1000);
            connect(fitTimer_,&QTimer::timeout,this,[this]{updateFit();});
        }
        fitJob_=QtConcurrent::run([state,problem=std::move(problem),snapshot=std::move(snapshot),
                                  experiment=std::move(experiment),maximumBeamEnergy,
                                  options=std::move(options),workers]() mutable {
            try {
                ibeamsim::IBeamEngine engine(snapshot.calculation(experiment,maximumBeamEnergy),workers);
                QStringList warnings;
                for (const auto &diagnostic:engine.preflight(experiment))
                    if (diagnostic.severity==ibeamsim::DiagnosticSeverity::warning)
                        warnings.append(QString::fromStdString(diagnostic.message));
                {
                    std::lock_guard lock(state->mutex);
                    state->warnings=std::move(warnings);
                }
                auto predictor=std::make_shared<ibeamfit::SimulatorPredictor>(engine);
                ibeamfit::Objective objective(std::move(problem),std::move(predictor));
                double published=std::numeric_limits<double>::infinity();
                auto last=FitClock::now()-1s;
                auto result=ibeamfit::fit(objective,std::move(options),[&](const ibeamfit::Progress &progress) {
                    const auto now=FitClock::now();
                    std::optional<ibeamfit::Result> snapshot;
                    if (progress.best_cost<published && now-last>=1s) {
                        snapshot=objective.best_result();
                        published=progress.best_cost;
                        last=now;
                    }
                    std::lock_guard lock(state->mutex);
                    state->progress=progress;
                    if (snapshot)
                        state->best=std::move(snapshot);
                    return state->stop.load();
                });
                QString elementalError;
                if (result.feasible() && state->captureElements.load()) {
                    try {
                        engine.reset_stop();
                        auto final=engine.simulate_batch(std::span(&result.experiment,1),true);
                        if (final.front().failure)
                            elementalError=QString::fromStdString(final.front().failure->message);
                        else
                            result.prediction.elemental_spectra=std::move(final.front().elemental_spectra);
                    } catch (const std::exception &exception) {
                        elementalError=QString::fromUtf8(exception.what());
                    }
                }
                const auto completed=FitClock::now();
                std::lock_guard lock(state->mutex);
                state->progress=objective.progress();
                state->best=std::move(result);
                state->elementalError=std::move(elementalError);
                state->completed=completed;
            } catch (const std::exception &exception) {
                std::lock_guard lock(state->mutex);
                state->error=QString::fromUtf8(exception.what());
                state->completed=FitClock::now();
            }
        });
        fitTimer_->start();
    } catch (const std::exception &exception) {
        error(QString::fromUtf8(exception.what()));
    }
}

QString Window::simulationFitScore() const {
    const auto data=curves_.find("Experimental"), prediction=curves_.find("Simulated");
    if (data==curves_.end() || data->second.empty() || prediction==curves_.end() || prediction->second.empty())
        return {};
    try {
        double cost=0.;
        for (const auto &region:fitRegions(project_.section({"fitting"}),data->second.size()))
            if (region.weight>0.)
                for (auto i=region.start;i<region.stop;++i) {
                    const auto theory=i<prediction->second.size() ? prediction->second[i] : 0.;
                    cost+=region.weight*ibeamfit::loss_value(*region.loss,data->second[i],theory);
                }
        if (std::isfinite(cost))
            return QString("χ² %1").arg(cost,0,'g',7);
    } catch (const std::invalid_argument &) {
        return "χ² unavailable (check ROIs)";
    }
    return "χ² unavailable";
}

void Window::stopCalculation() {
    if (simulationStop_) {
        simulationStop_->request_stop();
        plotStatus_->setText("Stopping calculation...");
    }
    stopUncertainty();
    if (fitState_)
        fitState_->stop=true;
}

void Window::setFitElementalCapture(bool enabled) {
    if (fitState_)
        fitState_->captureElements=enabled;
}

void Window::updateFit() {
    std::optional<ibeamfit::Result> result;
    ibeamfit::Progress progress;
    QString failure, elementalError;
    QStringList warnings;
    std::optional<FitClock::time_point> completed;
    {
        std::lock_guard lock(fitState_->mutex);
        result.swap(fitState_->best);
        progress=fitState_->progress;
        completed=fitState_->completed;
        failure=fitState_->error;
        elementalError=fitState_->elementalError;
        warnings.swap(fitState_->warnings);
    }
    for (const auto &warning:warnings)
        appendLog("Warning",warning);
    if (progress.invalid>fitState_->loggedInvalid) {
        appendLog("Warning",QString("Fit skipped %1 invalid candidates (%2 total).")
            .arg(progress.invalid-fitState_->loggedInvalid).arg(progress.invalid));
        fitState_->loggedInvalid=progress.invalid;
    }
    const bool finished=completed.has_value();
    const double seconds=std::chrono::duration<double>(completed.value_or(FitClock::now())-fitState_->started).count();
    const double rate=seconds>0. ? static_cast<double>(progress.spectra)/seconds : 0.;
    const auto locale=QLocale();
    const auto average=locale.toString(rate,'f',rate>0. && rate<10. ? 1 : 0);
    const auto recent=fitState_->spectrumRate.current(seconds,progress.spectra);
    const auto rates=QString("%1 / %2 spectra/s (current / avg)")
        .arg(locale.toString(recent,'f',recent>0. && recent<10. ? 1 : 0),average);
    const auto evaluations=locale.toString(static_cast<qulonglong>(progress.evaluations));
    const auto chiSquared=std::isfinite(progress.best_cost)
        ? QString(" · χ² %1").arg(progress.best_cost,0,'g',7) : QString{};
    if (result && result->feasible()) {
        const auto &experiment=result->experiment;
        const auto &m=experiment.setup.measurements.front();
        updateFitSetupValue("energy_kev",m.beam.energy);
        updateFitSetupValue("energy_spread_fwhm_kev",m.beam.spread);
        updateFitSetupValue("resolution_fwhm_kev",m.detector.resolution);
        updateFitSetupValue("offset_kev",m.detector.calibrationOffset);
        updateFitSetupValue("linear_kev_per_channel",m.detector.calibrationLinear);
        updateFitSetupValue("quadratic_kev_per_channel2",m.detector.calibrationQuadratic);
        updateFitSetupValue("particles_sr",m.acquisition.effective_particles_sr());
        if (readLayers(project_.section({"sample"}))!=experiment.sample.layers) {
            toml::array rows;
            for (const auto &layer:experiment.sample.layers)
                rows.push_back(encodeLayer(layer));
            project_.section({"sample"}).insert_or_assign("layers",std::move(rows));
        }
        std::erase_if(curves_,[](const auto &entry){return entry.first.ends_with("-Contribution");});
        if (!result->prediction.spectra.empty())
            curves_["Simulated"]=std::move(result->prediction.spectra.front().counts);
        for (auto &entry:result->prediction.elemental_spectra)
            curves_[entry.element+"-Contribution"]=std::move(entry.counts);
        if (finished)
            project_.section({"fitting"}).insert_or_assign("result",toml::table{
                {"cost",result->cost},{"evaluations",static_cast<std::int64_t>(result->evaluations)},
                {"status",result->status}});
        dirty_=true;
        ++revision_;
        clearLayerFitValues();
        refreshLayers();
        refreshTitle();
        refreshCatalog();
        refreshPlot();
    }
    if (!finished) {
        const auto budget=fitState_->budget;
        const auto remaining=budget-std::min(budget,progress.evaluations);
        const auto eta=progress.evaluations>0 ? fitDuration(seconds*static_cast<double>(remaining)/progress.evaluations,true)
                                              : QString("—");
        plotStatus_->setText(QString("%1 · %2 · ETA %3 · %4/%5 candidates%6")
            .arg(fitState_->stop.load() ? "Stopping" : "Fitting",rates,eta,evaluations,
                 locale.toString(static_cast<qulonglong>(budget)),chiSquared));
    }
    if (finished) {
        fitTimer_->stop();
        fitState_.reset();
        running_=false;
        lockAnalysisEditors(false);
        startFitAction_->setEnabled(true);
        uncertaintyAction_->setEnabled(true);
        simulateAction_->setEnabled(true);
        stopCalculationAction_->setEnabled(false);
        const bool failed=!failure.isEmpty() || !result || !result->feasible();
        const auto status=failed ? "Fit failed" : result->status=="cancelled" ? "Fit stopped" : "Fit complete";
        const auto summary=QString("%1 · %2 avg · Elapsed %3 · %4 spectra%5")
            .arg(status,average+" spectra/s",fitDuration(seconds),locale.toString(static_cast<qulonglong>(progress.spectra)),chiSquared);
        plotStatus_->setText(elementalError.isEmpty() ? summary : summary+" · Elemental calculation failed");
        plotStatus_->setToolTip(elementalError.isEmpty() ? summary : summary+"\n"+elementalError);
        appendLog("Info",summary);
        if (!elementalError.isEmpty())
            appendLog("Error",elementalError);
        if (failed)
            error(failure.isEmpty() ? "The fit did not produce a feasible solution." : failure);
    }
}

bool Window::smokeFit(const fs::path &destination) {
    auto experiment=project_.experiment();
    const auto &measurement=experiment.setup.measurements.front();
    const auto fixedFwhm=measurement.detector.resolution+1.;
    ibeamcore::write_parameter(experiment,ibeamcore::DetectorResolution{measurement.label},fixedFwhm);
    ibeamsim::IBeamEngine engine(project_.calculation(experiment));
    auto starting=engine.simulate_batch(std::span(&experiment,1),false).front();
    if (starting.failure || starting.spectra.empty() || starting.spectra.front().counts.size()<2)
        return false;
    const double exposure=experiment.setup.measurements.front().acquisition.effective_particles_sr();
    curves_["Experimental"]=starting.spectra.front().counts;
    curves_["Simulated"]=curves_["Experimental"];
    if (simulationFitScore()!="χ² 0")
        return false;
    for (auto &value:curves_["Experimental"])
        value*=1.1;
    refreshDefaultFitRegion();
    if (fitRegions_->rowCount()!=1 || fitRegions_->item(0,0)->text()!="0" ||
        fitRegions_->item(0,1)->text()!=QString::number(curves_["Experimental"].size()-1))
        return false;
    for (int i=0;i<fitParameters_->rowCount();++i) {
        const auto key=fitParameters_->item(i,0)->data(Qt::UserRole).toString();
        if (key=="particles_sr") {
            fitParameters_->item(i,valueColumn)->setText(precise(.95*exposure));
            fitParameters_->item(i,1)->setCheckState(Qt::Checked);
        } else if (key=="resolution_fwhm_kev") {
            fitParameters_->item(i,valueColumn)->setText(precise(fixedFwhm));
        }
    }
    if (std::abs(project_.experiment().setup.measurements.front().acquisition.effective_particles_sr()/exposure-.95)>1e-12)
        return false;
    for (auto *field:settings_->widget(0)->findChildren<QLineEdit *>())
        if (field->property("setupKey").toString()=="particles_sr") {
            field->setText(precise(.96*exposure));
            QMetaObject::invokeMethod(field,"editingFinished");
            break;
        }
    for (int i=0;i<fitParameters_->rowCount();++i)
        if (fitParameters_->item(i,0)->data(Qt::UserRole).toString()=="particles_sr" &&
            fitParameters_->item(i,valueColumn)->text()!=precise(.96*exposure))
            return false;
    fitOptimizer_->setCurrentIndex(fitOptimizer_->findData("NelderMead"));
    auto *locality=settings_->findChild<QLineEdit *>("optimizer.NelderMead.locality_factor");
    if (!locality || settings_->tabText(settings_->count()-2)!="Optimizer" || fitOptimizer_->count()!=9)
        return false;
    locality->setText("0.08");
    fitBudget_->setValue(80);
    if (fitParametersGroup_->title()!=QString("Parameters (1 free, %1 fixed)").arg(fitParameters_->rowCount()-1) ||
        !elements_->isChecked())
        return false;
    startFit();
    if (!running_ || !settings_->isEnabled() || !layerList_->isEnabled() ||
        fitOptimizer_->isEnabled() || !fitParameters_->viewport()->isEnabled() ||
        fitParameters_->item(0,valueColumn)->flags().testFlag(Qt::ItemIsEditable) ||
        fitParameters_->item(0,1)->flags().testFlag(Qt::ItemIsUserCheckable) ||
        layerEditButtons_.front()->isEnabled())
        return false;
    refreshFitParameters();
    if (fitParameters_->item(0,valueColumn)->flags().testFlag(Qt::ItemIsEditable) ||
        fitParameters_->item(0,1)->flags().testFlag(Qt::ItemIsUserCheckable))
        return false;
    const int originalTab=settings_->currentIndex();
    settings_->setCurrentWidget(settings_->widget(settings_->count()-1));
    settings_->setCurrentIndex(originalTab);
    QEventLoop loop;
    QTimer watchdog;
    watchdog.setSingleShot(true);
    connect(&watchdog,&QTimer::timeout,&loop,&QEventLoop::quit);
    QTimer poll;
    connect(&poll,&QTimer::timeout,&loop,[&] { if (!running_) loop.quit(); });
    watchdog.start(15000);
    poll.start(25);
    if (running_)
        loop.exec();
    const auto fitted=project_.experiment().setup.measurements.front();
    if (running_ || std::abs(fitted.acquisition.effective_particles_sr()/exposure-1.1)>1e-3 ||
        fitted.detector.resolution!=fixedFwhm || !curves_.contains("Cu-Contribution") ||
        !fitParameters_->item(0,valueColumn)->flags().testFlag(Qt::ItemIsEditable) ||
        !fitParameters_->item(0,1)->flags().testFlag(Qt::ItemIsUserCheckable) ||
        !plotStatus_->text().contains("spectra/s avg") || !plotStatus_->text().contains("Elapsed"))
        return false;
    for (int i=0;i<fitParameters_->rowCount();++i)
        if (fitParameters_->item(i,0)->data(Qt::UserRole).toString()=="particles_sr" &&
            fitParameters_->item(i,valueColumn)->text()!=precise(fitted.acquisition.effective_particles_sr()))
            return false;
    if (!smokeUncertainty())
        return false;
    auto copy=project_;
    copy.save(destination);
    const auto saved=Project::open(destination);
    const auto &fit=saved.section({"fitting"});
    const auto thickness=project_.experiment().sample.layers.front().thickness;
    for (int i=0;i<fitParameters_->rowCount();++i) {
        const auto key=fitParameters_->item(i,0)->data(Qt::UserRole).toString();
        if (key=="layer.1.thickness")
            fitParameters_->item(i,valueColumn)->setText(precise(thickness+10.));
        if (key=="layer.1.Cu")
            fitParameters_->item(i,valueColumn)->setText("0.5");
    }
    if (project_.experiment().sample.layers.front().thickness!=thickness+10. ||
        syncFitLayers() || !syncFitLayers(true) ||
        project_.experiment().sample.layers.front().species.front().concentration!=1.)
        return false;
    return fit["optimizer"].value_or("")==std::string_view("NelderMead") &&
        fit["optimizer_settings"]["NelderMead"]["locality_factor"].value_or(0.)==.08 &&
        fit["n_threads"].value_or(0)==fitWorkers_->value() &&
        fit["parameters"]["particles_sr"]["fit"].value_or(false) &&
        std::abs(saved.experiment().setup.measurements.front().acquisition.effective_particles_sr()/exposure-1.1)<1e-3 &&
        fit["result"]["evaluations"].value_or(0)>1;
}
} // namespace ibeamsim_gui
