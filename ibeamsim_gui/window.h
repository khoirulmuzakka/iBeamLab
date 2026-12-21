#pragma once
#include "views.h"
#include "catalog.h"
#include <ibeamfit/optimizer.h>

#include <QFutureWatcher>
#include <QMainWindow>
#include <QPointer>
#include <atomic>
#include <memory>
#include <optional>
#include <stop_token>

class QCheckBox;
class QDoubleSpinBox;
class QDialog;
class QGroupBox;
class QLabel;
class QLineEdit;
class QListWidget;
class QPushButton;
class QTabWidget;
class QTableWidget;
class QTreeWidget;
class QFormLayout;
class QComboBox;
class QSpinBox;
class QTimer;
class QAction;
class QMenu;
class QProgressDialog;

namespace ibeamsim_gui {
struct UncertaintyReport;
class Window final : public QMainWindow {
public:
    explicit Window(const fs::path &templateFile, const fs::path &initialFile = {});
    ~Window() override;
    bool smokeTest();
protected:
    void closeEvent(QCloseEvent *) override;
private:
    void buildUi();
    void lockAnalysisEditors(bool locked);
    QWidget *buildSettings(bool calculation);
    QWidget *buildSample();
    QWidget *buildPlot();
    QWidget *buildCatalog();
    QWidget *buildFitting();
    QWidget *buildOptimizerSettings();
    QWidget *buildUncertainty();
    void startUncertainty();
    void stopUncertainty();
    void updateUncertainty();
    void finishUncertainty();
    bool smokeUncertainty();
    std::pair<ibeamfit::Problem,ibeamcore::Experiment> makeFitProblem(bool atCurrentValues) const;
    ibeamfit::Options makeOptimizerOptions(const std::string &algorithm) const;
    void refreshFitParameters();
    void setFitParametersReadOnly(bool readOnly);
    void updateFitSetupValue(std::string_view key,double value);
    bool syncFitLayers(bool rescale = false);
    void clearLayerFitValues(int layer = -1);
    void updateFreeParameterCount();
    void refreshDefaultFitRegion();
    void remapFitLayers(int row,int shift);
    void storeFittingSettings();
    void startFit();
    QString simulationFitScore() const;
    void stopCalculation();
    void setFitElementalCapture(bool enabled);
    void updateFit();
    bool smokeFit(const fs::path &destination);
    void refreshLayers(int keep = 0,bool refreshParameters = true);
    void refreshDepthProfile(const std::vector<ibeamcore::Layer> &);
    void refreshCatalog();
    void refreshPlot();
    void refreshSurfaceEdges();
    void changed(QString status = {});
    void open();
    void openProject(const QString &path);
    void refreshRecentFiles();
    bool save(bool choose);
    bool confirmClose();
    void prepareProjectCatalog();
    bool scan(bool choose, bool showProgress = true);
    void toggleCrossSection(std::size_t index,bool checked);
    void revealSelectedCrossSection(std::size_t index);
    void updateRange(bool remove);
    void autoSelectCrossSections();
    void downloadSigmaCalc();
    Project &catalogProject();
    void crossSectionsChanged();
    void editLayer(int mode);
    void editFoil();
    void editDetectorGeometry();
    void refreshGeometricalStraggling();
    void simulate();
    void readMeasured();
    void importMeasured(const QString &path);
    void exportCsv();
    void error(const QString &);
    void appendLog(const char *level,const QString &message);
    void showLog();
    bool validFields();
    void refreshTitle();

    Project project_;
    std::optional<toml::table> copiedLayer_;
    fs::path template_;
    Curves curves_;
    Catalog catalog_;
    std::optional<Project> catalogDraft_;
    std::optional<Catalog> catalogBeforeFolderChange_;
    QString catalogScanFolder_;
    std::vector<std::tuple<std::string,std::string,std::string,std::size_t>> windows_;
    std::shared_ptr<std::atomic_bool> stopScan_;
    QFutureWatcher<Catalog> catalogJob_;
    struct Simulation { ibeamcore::simulation::Result result; QString error; };
    std::optional<std::stop_source> simulationStop_;
    QFutureWatcher<Simulation> simulationJob_;
    struct EdgeResult {
        unsigned request;
        std::vector<ibeamsim::SurfaceEdge> edges;
        QString error;
    };
    QFutureWatcher<EdgeResult> edgeJob_;
    unsigned edgeRequest_ = 0;
    bool edgeInFlight_ = false;
    struct FitState;
    std::shared_ptr<FitState> fitState_;
    QFuture<void> fitJob_;
    struct UncertaintyState;
    std::shared_ptr<UncertaintyState> uncertaintyState_;
    std::shared_ptr<UncertaintyReport> uncertaintyReport_;
    QFutureWatcher<void> uncertaintyJob_;
    unsigned revision_ = 0, runningRevision_ = 0;
    bool dirty_ = false, running_ = false;

    QListWidget *layerList_ = nullptr;
    QList<QPushButton *> layerEditButtons_;
    QList<QPointer<QWidget>> analysisLockedEditors_;
    StackView *stack_ = nullptr;
    SpectrumView *plot_ = nullptr;
    SpectrumView *depthProfile_ = nullptr;
    QTabWidget *settings_ = nullptr;
    QTableWidget *fitRegions_ = nullptr, *fitParameters_ = nullptr;
    QGroupBox *fitParametersGroup_ = nullptr;
    QComboBox *fitOptimizer_ = nullptr;
    QSpinBox *fitBudget_ = nullptr, *fitWorkers_ = nullptr;
    QTimer *fitTimer_ = nullptr;
    QTreeWidget *available_ = nullptr, *selected_ = nullptr;
    QTreeWidget *crossSectionSummary_ = nullptr;
    QDialog *catalogDialog_ = nullptr;
    QProgressDialog *scanProgress_ = nullptr;
    QLabel *folder_ = nullptr, *catalogStatus_ = nullptr, *plotStatus_ = nullptr;
    QLabel *selectedR33Count_ = nullptr;
    QLineEdit *search_ = nullptr;
    QDoubleSpinBox *angle_ = nullptr, *tolerance_ = nullptr;
    QCheckBox *elements_ = nullptr;
    QCheckBox *elementEdges_ = nullptr;
    QCheckBox *geometricalStraggling_ = nullptr;
    QCheckBox *autoIsotropy_ = nullptr;
    QMenu *elementMenu_ = nullptr;
    QMenu *recentFilesMenu_ = nullptr;
    QPushButton *diagnostics_ = nullptr;
    QPushButton *plotWarnings_ = nullptr;
    QStringList simulationWarnings_;
    QAction *sampleViewAction_ = nullptr;
    QAction *simulateAction_ = nullptr;
    QAction *startFitAction_ = nullptr, *stopCalculationAction_ = nullptr;
    QAction *uncertaintyAction_ = nullptr;
    QPushButton *uncertaintyReportButton_ = nullptr;
    QTimer *uncertaintyTimer_ = nullptr;
    QStringList logEntries_;
    QDialog *logDialog_ = nullptr;
    QTimer *logTimer_ = nullptr;
};
}

