#include "theme.h"

#include <QApplication>
#include <QPalette>
#include <QSettings>
#include <QToolTip>
#include <algorithm>

namespace ibeamsim_gui {
namespace {
QSettings settings() { return QSettings("iBeamLab","iBeamSim"); }
}

bool darkMode() { return settings().value("view/darkMode",false).toBool(); }
int windowScale() { return std::clamp(settings().value("view/scalePercent",100).toInt(),75,175); }
void setWindowScale(int percent) { settings().setValue("view/scalePercent",percent); }
void setDarkMode(bool enabled) {
    settings().setValue("view/darkMode",enabled);
    applyTheme(enabled);
}

void applyTheme(bool dark) {
    QPalette palette;
    palette.setColor(QPalette::Window,QColor(dark ? "#18191c" : "#eeedea"));
    palette.setColor(QPalette::Base,QColor(dark ? "#222328" : "#ffffff"));
    palette.setColor(QPalette::AlternateBase,QColor(dark ? "#313339" : "#e5e5e3"));
    palette.setColor(QPalette::WindowText,QColor(dark ? "#f7f8fa" : "#17181c"));
    palette.setColor(QPalette::Text,palette.color(QPalette::WindowText));
    palette.setColor(QPalette::Button,palette.color(QPalette::Base));
    palette.setColor(QPalette::ButtonText,palette.color(QPalette::WindowText));
    palette.setColor(QPalette::Highlight,QColor(dark ? "#465879" : "#c2d5ee"));
    palette.setColor(QPalette::HighlightedText,QColor(dark ? "#ffffff" : "#102038"));
    palette.setColor(QPalette::Mid,QColor(dark ? "#787d89" : "#90939c"));
    palette.setColor(QPalette::Link,QColor(dark ? "#d2c8ff" : "#453373"));
    palette.setColor(QPalette::ToolTipBase,QColor(dark ? "#303134" : "#fffefd"));
    palette.setColor(QPalette::ToolTipText,palette.color(QPalette::WindowText));
    palette.setColor(QPalette::Disabled,QPalette::ButtonText,QColor(dark ? "#a09e9c" : "#797571"));
    palette.setColor(QPalette::Disabled,QPalette::Text,palette.color(QPalette::Disabled,QPalette::ButtonText));
    palette.setColor(QPalette::Disabled,QPalette::WindowText,palette.color(QPalette::Disabled,QPalette::ButtonText));
    qApp->setPalette(palette);
    QToolTip::setPalette(palette);
    QString styles=QString::fromLatin1(R"(
        QMainWindow, QScrollArea, QTabWidget::pane, QMenuBar, QMenu { background: palette(window); }
        QMenuBar::item { font-size: 11pt; padding: 6px 12px 6px 34px; }
        QMenuBar::item:selected, QMenu::item:selected { background: palette(highlight); }
        QWidget { font-family: "Segoe UI"; font-size: 10pt; }
        QToolTip { color: palette(tooltip-text); background-color: palette(tooltip-base);
                   border: 1px solid palette(mid); padding: 5px; }
        QGroupBox { background: palette(base); border: 1px solid palette(mid); border-radius: 9px;
                    font-weight: 600; margin-top: 16px; padding: 12px 8px 8px 8px; }
        QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; }
        QGroupBox#samplePanel { padding: 4px; }
        QPushButton, QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {
            background: palette(base); border: 1px solid palette(mid); border-radius: 5px; padding: 5px 8px;
        }
        QPushButton:hover { background: palette(highlight); border-color: palette(link); }
        QPushButton[periodicElement="true"]:checked { background: palette(highlight); border-color: palette(link); }
        QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: palette(link); }
        QTreeView, QListView, QTableView { border: 1px solid palette(mid); border-radius: 5px; background: palette(base);
                               alternate-background-color: palette(alternate-base); }
        QHeaderView::section { color: palette(window-text); background: palette(alternate-base);
                               border: 1px solid palette(mid); padding: 3px 4px; }
        QTreeView::item, QListView::item { min-height: 23px; }
        QTreeView::item:selected, QListView::item:selected { background: palette(highlight); color: palette(highlighted-text); }
        QTabWidget::pane { border: none; }
        QTabBar { background: palette(alternate-base); border: none; border-radius: 8px; }
        QTabBar::tab { background: transparent; color: palette(window-text);
                       border: none; border-radius: 8px;
                       padding: 7px 8px; margin: 3px 2px 4px; }
        QTabBar::tab:hover:!selected { background: palette(button); }
        QTabBar::tab:selected { background: palette(highlight); color: palette(highlighted-text); }
        QStatusBar#plotStatusBar { background: transparent; border: none; }
        QStatusBar#plotStatusBar::item { border: none; }
        QStatusBar#plotStatusBar, QStatusBar#plotStatusBar QLabel { font-size: 9pt; }
        QPushButton#statusWarnings { font-size: 9pt; padding: 0px 6px; }
    )");
    styles += QStringLiteral(
        "QPushButton:disabled, QComboBox:disabled, QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled "
        "{ color: %1; background: %2; border-color: %3; } QLabel:disabled { color: %1; }")
        .arg(dark ? "#a5a9b3" : "#5c5b61",dark ? "#17191d" : "#d9d9db",dark ? "#44474f" : "#a8a8ad");
    // Tinted surfaces and slightly stronger borders keep groups recognizable in both themes.
    struct GroupTone {
        const char *name;
        const char *lightSurface;
        const char *lightBorder;
        const char *darkSurface;
        const char *darkBorder;
    };
    constexpr GroupTone tones[] = {
        {"beam",           "#ebeff4", "#c5ceda", "#292f38", "#4b586a"},
        {"geometry",       "#f0ebf4", "#d0c5da", "#342c3b", "#5d4d69"},
        {"detector",       "#edf0e7", "#c9d1b9", "#2d3329", "#505d45"},
        {"exposure",       "#f4eee3", "#d8cbb5", "#352e25", "#62513c"},
        {"cross-sections", "#f0eaf4", "#d2c4dd", "#332b3b", "#604d6d"},
        {"transport",      "#e9eef4", "#c4cedb", "#29303b", "#485870"},
        {"incident",       "#f4eee5", "#dbceb8", "#362e25", "#645239"},
        {"outgoing",       "#f4eae7", "#dac5be", "#3a2c29", "#694b42"},
        {"stopping",       "#edf0e6", "#c9d1ba", "#2d3328", "#505d43"},
        {"straggling",     "#f3eaf0", "#d7c3d0", "#382c35", "#644a5c"},
        {"scattering",     "#e9eeec", "#c5d0ca", "#293532", "#4b5c55"},
        {"response",       "#eeeae6", "#d2c7be", "#332e2b", "#605149"},
    };
    for (const auto &tone:tones)
        styles += QStringLiteral("QGroupBox[settingsTone=\"%1\"] { background: %2; border-color: %3; }")
            .arg(QString::fromLatin1(tone.name),
                 QString::fromLatin1(dark ? tone.darkSurface : tone.lightSurface),
                 QString::fromLatin1(dark ? tone.darkBorder : tone.lightBorder));
    qApp->setStyleSheet(styles);
}
}

