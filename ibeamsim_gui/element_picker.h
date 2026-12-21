#pragma once

#include <QString>
#include <QStringList>

class QWidget;

namespace ibeamsim_gui {
// An empty result means the picker was cancelled.
QString chooseElement(QWidget *parent, const QString &current = {}, const QStringList &excluded = {});
QString chooseProjectile(QWidget *parent, const QString &current);
}
