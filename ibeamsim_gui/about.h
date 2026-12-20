#pragma once

class QAction;
class QWidget;

namespace ibeamsim_gui {
void showAbout(QWidget *parent);
void openDocumentation(QWidget *parent);
void checkForUpdates(QWidget *parent, QAction *action);
}
