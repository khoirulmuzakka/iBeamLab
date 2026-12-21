#pragma once

#include <QByteArray>
#include <QString>
#include <QUrl>

namespace ibeamsim_gui {
QUrl sigmaCalcRequest(const QString &target, const QString &reaction, double angle);
QByteArray sigmaCalcR33(const QByteArray &response, const QUrl &source);
}
