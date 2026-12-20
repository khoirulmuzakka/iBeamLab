#include "splash.h"

#include <QApplication>
#include <QEventLoop>
#include <QFileInfo>
#include <QMouseEvent>
#include <QPainter>
#include <QScreen>
#include <QTimer>

namespace ibeamsim_gui {
namespace {
QPixmap projectSplash(const QString &project, const QScreen *screen) {
    const QSize size(440,176);
    const auto ratio=screen ? screen->devicePixelRatio() : 1.;
    QPixmap pixmap(size*ratio);
    pixmap.setDevicePixelRatio(ratio);
    const auto palette=qApp->palette();
    pixmap.fill(palette.color(QPalette::Window));
    QPainter painter(&pixmap);
    painter.setRenderHint(QPainter::Antialiasing);
    painter.setPen(palette.color(QPalette::Mid));
    painter.drawRect(QRect(QPoint{},size-QSize(1,1)));
    qApp->windowIcon().paint(&painter,QRect(30,46,74,74));
    painter.setPen(palette.color(QPalette::WindowText));
    auto font=qApp->font();
    font.setPointSize(21);
    font.setWeight(QFont::DemiBold);
    painter.setFont(font);
    painter.drawText(QRect(126,36,284,46),Qt::AlignVCenter,"iBeamSim");
    font=qApp->font();
    font.setPointSize(10);
    painter.setFont(font);
    if (project.isEmpty()) {
        painter.drawText(QRect(126,89,284,23),Qt::AlignVCenter,"Starting iBeamSim…");
    } else {
        painter.drawText(QRect(126,89,284,23),Qt::AlignVCenter,"Opening project…");
        painter.drawText(QRect(126,116,284,25),Qt::AlignVCenter,
            painter.fontMetrics().elidedText(QFileInfo(project).fileName(),Qt::ElideMiddle,284));
    }
    return pixmap;
}
}

ProjectSplash::ProjectSplash(const QString &project,QScreen *screen)
    : QSplashScreen(screen ? screen : qApp->primaryScreen(),projectSplash(project,screen ? screen : qApp->primaryScreen()),
                    Qt::WindowStaysOnTopHint) {
    setWindowTitle(project.isEmpty() ? "Starting iBeamSim" : "Opening iBeamSim project");
    show();
    qApp->processEvents(QEventLoop::ExcludeUserInputEvents);
    visibleTime_.start();
}

void ProjectSplash::complete() {
    const auto remaining=500-visibleTime_.elapsed();
    if (remaining>0) {
        QEventLoop delay;
        QTimer timer;
        timer.setSingleShot(true);
        timer.setTimerType(Qt::PreciseTimer);
        connect(&timer,&QTimer::timeout,&delay,&QEventLoop::quit);
        timer.start(static_cast<int>(remaining));
        delay.exec(QEventLoop::ExcludeUserInputEvents);
    }
    close();
}

void ProjectSplash::mousePressEvent(QMouseEvent *event) { event->ignore(); }
}
