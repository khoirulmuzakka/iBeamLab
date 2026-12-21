#include "window.h"
#include <QApplication>
#include <QAbstractItemView>
#include <QAbstractSpinBox>
#include <QComboBox>
#include <QCoreApplication>
#include <QWheelEvent>
#include <QMessageBox>
#include <QIcon>
#include <optional>
#include "splash.h"
#include "theme.h"

namespace {
class EditorWheelFilter final : public QObject {
    bool eventFilter(QObject *receiver, QEvent *event) override {
        if (event->type() != QEvent::Wheel)
            return false;
        auto *combo = qobject_cast<QComboBox *>(receiver);
        if (!combo)
            combo = qobject_cast<QComboBox *>(receiver->parent());
        auto *spin = qobject_cast<QAbstractSpinBox *>(receiver);
        if (!spin)
            spin = qobject_cast<QAbstractSpinBox *>(receiver->parent());
        if (!spin && (!combo || combo->view()->isVisible()))
            return false;
        auto *editor = spin ? static_cast<QWidget *>(spin) : combo;
        for (auto *parent = editor->parentWidget(); parent; parent = parent->parentWidget()) {
            if (auto *scroll = qobject_cast<QAbstractScrollArea *>(parent)) {
                const auto &wheel = *static_cast<QWheelEvent *>(event);
                auto *viewport = scroll->viewport();
                QWheelEvent forwarded(viewport->mapFromGlobal(wheel.globalPosition()), wheel.globalPosition(),
                                      wheel.pixelDelta(), wheel.angleDelta(), wheel.buttons(), wheel.modifiers(),
                                      wheel.phase(), wheel.inverted(), wheel.source(), wheel.pointingDevice());
                QCoreApplication::sendEvent(viewport, &forwarded);
                break;
            }
        }
        return true;
    }
};
}

int main(int argc,char **argv) {
    const auto scale=ibeamsim_gui::windowScale();
    if (scale!=100)
        qputenv("QT_SCALE_FACTOR",QByteArray::number(scale/100.));
    QApplication app(argc,argv);
    EditorWheelFilter editorWheelFilter;
    app.installEventFilter(&editorWheelFilter);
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


