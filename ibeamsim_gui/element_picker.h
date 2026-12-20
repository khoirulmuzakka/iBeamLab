#pragma once

#include <QString>

class QWidget;

namespace ibeamsim_gui {
// An empty result means the picker was cancelled.
QString chooseElement(QWidget *parent, const QString &current = {});
QString chooseProjectile(QWidget *parent, const QString &current);
}
