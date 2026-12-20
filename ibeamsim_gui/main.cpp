#include "window.h"
#include <QApplication>
#include <QCoreApplication>
#include <QMessageBox>
#include <QIcon>
#include <optional>
#include "splash.h"
#include "theme.h"

int main(int argc,char **argv) {
    const auto scale=ibeamsim_gui::windowScale();
    if (scale!=100)
        qputenv("QT_SCALE_FACTOR",QByteArray::number(scale/100.));
    QApplication app(argc,argv);
    app.setApplicationName("iBeamSim");
    app.setApplicationVersion(IBEAMSIM_APP_VERSION);
    app.setWindowIcon(QIcon(":/ibeamsim/app-icon.ico"));
    app.setStyle("Fusion");
    ibeamsim_gui::applyTheme(ibeamsim_gui::darkMode());
    const auto arguments=app.arguments();
    const auto templateFile=ibeamsim_gui::localPath(QCoreApplication::applicationDirPath()+"/template.isim");
    const bool smoke=arguments.contains("--smoke-test");
    std::optional<ibeamsim_gui::ProjectSplash> splash;
    try {
        const auto file=arguments.size()>1 && !smoke ? ibeamsim_gui::localPath(arguments[1]) : std::filesystem::path{};
        if (!smoke)
            splash.emplace(file.empty() ? QString{} : ibeamsim_gui::displayPath(file));
        ibeamsim_gui::Window window(templateFile,file);
        if (splash) {
            splash->complete();
            splash.reset();
        }
        window.show();
        if (smoke) {
            app.processEvents();
            return window.smokeTest() ? 0 : 1;
        }
        return app.exec();
    } catch (const std::exception &error) {
        if (splash)
            splash->complete();
        if (smoke)
            qWarning("Smoke test: %s",error.what());
        else
            QMessageBox::critical(nullptr,"iBeamSim",QString::fromUtf8(error.what()));
        return 1;
    }
}


