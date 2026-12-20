#pragma once

#include <QElapsedTimer>
#include <QSplashScreen>

namespace ibeamsim_gui {
class ProjectSplash final : public QSplashScreen {
public:
    explicit ProjectSplash(const QString &project, QScreen *screen = nullptr);
    void complete();

protected:
    void mousePressEvent(QMouseEvent *) override;

private:
    QElapsedTimer visibleTime_;
};
}
