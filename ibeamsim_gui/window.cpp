#include "window.h"
#include "spectrum_rate.h"
#include "theme.h"
#include "sigmacalc.h"
#include "about.h"
#include "element_picker.h"
#include "uncertainty_report.h"
#include <QActionGroup>
#include <ibeamcore/isotopes.h>

#include <QAction>
#include <QApplication>
#include <QCheckBox>
#include <QScrollBar>
#include <QTabBar>
#include <QCloseEvent>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDateTime>
#include <QClipboard>
#include <QDesktopServices>
#include <QDir>
#include <QDoubleSpinBox>
#include <QSpinBox>
#include <QEventLoop>
#include <QFile>
#include <QFileDialog>
#include <QFormLayout>
#include <QGroupBox>
#include <QHeaderView>
#include <QHelpEvent>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMenuBar>
#include <QToolBar>
#include <QStyle>
#include <QMouseEvent>
#include <QWheelEvent>
#include <QMenu>
#include <QFileInfo>
#include <QPixmap>
#include <QPainter>
#include <QTimer>
#include <QTemporaryDir>
#include <QTemporaryFile>
#include <QStandardPaths>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <array>
#include <limits>
#include <numbers>
#include <set>
#include <utility>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QRegularExpression>
#include <QSaveFile>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QScrollBar>
#include <QShortcut>
#include <QSettings>
#include <QProgressDialog>
#include <QSplitter>
#include <QStatusBar>
#include <QStandardItemModel>
#include <QStyledItemDelegate>
#include <QTableWidget>
#include <QStackedWidget>
#include <QTabWidget>
#include <QTextStream>
#include <QTextCursor>
#include <QStringDecoder>
#include <QToolTip>
#include <QTreeWidget>
#include <QVBoxLayout>
#include <QtConcurrent/QtConcurrentRun>
#include <algorithm>
#include <cmath>
#include <functional>

namespace ibeamsim_gui {
namespace {
constexpr int catalogIndexRole = Qt::UserRole + 1;
constexpr int r33PathRole = Qt::UserRole + 2;
constexpr auto srimFolderKey = "stopping/srimFolder";

bool isSrimInstallation(const QString &folder) {
    if (folder.isEmpty())
        return false;
    const QDir directory(folder);
    return QFileInfo(directory.filePath("SR Module/SRModule.exe")).isFile() &&
        QFileInfo(directory.filePath("Data/ATOMDATA")).isFile();
}

class SrimFolderEdit final : public QLineEdit {
public:
    using QLineEdit::QLineEdit;
    std::function<void()> browse;

protected:
    void mouseDoubleClickEvent(QMouseEvent *event) override {
        if (event->button()==Qt::LeftButton && browse) {
            event->accept();
            browse();
        } else {
            QLineEdit::mouseDoubleClickEvent(event);
        }
    }
};

class MainMenuBar final : public QMenuBar {
public:
    using QMenuBar::QMenuBar;

    QMenu *addIconMenu(const QString &label, QStyle::StandardPixmap icon) {
        auto *menu=addMenu(label);
        icons_.emplace_back(menu->menuAction(),icon);
        return menu;
    }

protected:
    void paintEvent(QPaintEvent *event) override {
        QMenuBar::paintEvent(event);
        QPainter painter(this);
        constexpr int size=18;
        for (const auto &[action,icon]:icons_) {
            const auto rect=actionGeometry(action);
            if (rect.isEmpty())
                continue;
            const auto x=layoutDirection()==Qt::RightToLeft ? rect.right()-size-7 : rect.left()+8;
            style()->standardIcon(icon,nullptr,this).paint(&painter,x,rect.center().y()-size/2,size,size);
        }
    }

private:
    std::vector<std::pair<QAction *,QStyle::StandardPixmap>> icons_;
};

enum class ToolGlyph { importSpectrum, calculate, fit, uncertainty, sampleView, log };

QIcon toolIcon(ToolGlyph glyph) {
    QPixmap pixmap(56,56);
    pixmap.setDevicePixelRatio(2.);
    pixmap.fill(Qt::transparent);
    QPainter painter(&pixmap);
    painter.setRenderHint(QPainter::Antialiasing);
    painter.scale(1.4,1.4);
    painter.setPen(QPen(QColor("#5089c2"),1.6,Qt::SolidLine,Qt::RoundCap,Qt::RoundJoin));
    const auto stroke=[&](std::initializer_list<QPointF> points) {
        painter.drawPolyline(points.begin(),static_cast<int>(points.size()));
    };
    switch (glyph) {
    case ToolGlyph::importSpectrum:
        stroke({{2.5,12.},{2.5,17.},{17.5,17.},{17.5,12.}});
        stroke({{10.,3.},{10.,13.}});
        stroke({{6.,9.},{10.,13.},{14.,9.}});
        break;
    case ToolGlyph::calculate:
        stroke({{3.,3.},{3.,17.},{18.,17.}});
        stroke({{5.,14.},{8.,13.},{10.,5.},{13.,13.},{17.,11.}});
        break;
    case ToolGlyph::fit:
        stroke({{3.,16.},{7.,12.},{11.,11.},{17.,4.}});
        painter.drawEllipse(QPointF(5.5,9.),.7,.7);
        painter.drawEllipse(QPointF(13.5,12.),.7,.7);
        break;
    case ToolGlyph::uncertainty:
        for (const QPointF point : {QPointF(5.,12.),QPointF(10.,7.),QPointF(15.,10.)}) {
            painter.drawLine(point-QPointF(0.,3.5),point+QPointF(0.,3.5));
            painter.drawLine(point-QPointF(2.,3.5),point+QPointF(2.,-3.5));
            painter.drawLine(point+QPointF(-2.,3.5),point+QPointF(2.,3.5));
        }
        break;
    case ToolGlyph::sampleView:
        stroke({{2.5,3.},{2.5,17.},{17.5,17.}});
        stroke({{4.5,6.},{8.5,6.},{8.5,10.},{12.5,10.},{12.5,13.},{17.5,13.}});
        break;
    case ToolGlyph::log:
        painter.drawRoundedRect(QRectF(4.,2.,12.,16.),1.5,1.5);
        for (double y : {6.,10.,14.})
            painter.drawLine(QPointF(7.,y),QPointF(13.,y));
        break;
    }
    return QIcon(pixmap);
}

QString r33HeaderTooltip(const QString &path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly))
        return {};
    constexpr qsizetype maxHeaderBytes=16*1024;
    QByteArray header;
    bool truncated=false;
    while (!file.atEnd()) {
        const auto line=file.readLine(maxHeaderBytes-header.size()+1);
        auto marker=line.trimmed();
        if (marker.endsWith(':'))
            marker.chop(1);
        if (marker.trimmed().compare("data",Qt::CaseInsensitive)==0)
            break;
        header+=line;
        if (header.size()>=maxHeaderBytes) {
            truncated=true;
            break;
        }
    }
    QStringDecoder utf8(QStringDecoder::Utf8);
    QString text=utf8(header);
    if (utf8.hasError())
        text=QString::fromLatin1(header);
    if (text.trimmed().isEmpty())
        return {};
    if (truncated)
        text+="\n…";
    return "<qt><b>"+QFileInfo(path).fileName().toHtmlEscaped()+"</b><br><br>"+
        text.trimmed().toHtmlEscaped().replace('\n',"<br>")+"</qt>";
}

class CrossSectionTree final : public QTreeWidget {
protected:
    bool viewportEvent(QEvent *event) override {
        if (event->type()==QEvent::ToolTip) {
            auto *help=static_cast<QHelpEvent *>(event);
            const auto cell=indexAt(help->pos());
            if (cell.isValid() && cell.column()==0) {
                const auto path=cell.data(r33PathRole).toString();
                if (!path.isEmpty()) {
                    const auto tooltip=r33HeaderTooltip(path);
                    if (!tooltip.isEmpty()) {
                        QToolTip::showText(help->globalPos(),tooltip,viewport(),visualRect(cell));
                        return true;
                    }
                }
            }
        }
        return QTreeWidget::viewportEvent(event);
    }
};

class GripHandle final : public QSplitterHandle {
public:
    GripHandle(Qt::Orientation orientation,QSplitter *parent) : QSplitterHandle(orientation,parent) {
        setAttribute(Qt::WA_Hover);
    }

protected:
    void paintEvent(QPaintEvent *) override {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        painter.setPen(Qt::NoPen);
        painter.setBrush(underMouse() ? palette().text() : palette().mid());
        const auto center=QRectF(rect()).center();
        const QPointF step=orientation()==Qt::Horizontal ? QPointF(0.,5.) : QPointF(5.,0.);
        for (const int offset : {-1,0,1})
            painter.drawEllipse(center+step*offset,1.35,1.35);
    }
};

class GripSplitter final : public QSplitter {
public:
    explicit GripSplitter(Qt::Orientation orientation) : QSplitter(orientation) { setHandleWidth(12); }
    void rememberSizes(const QString &name) {
        const auto key="window/splitters/"+name;
        const auto state=QSettings("iBeamLab","iBeamSim").value(key).toByteArray();
        if (!state.isEmpty())
            restoreState(state);
        connect(this,&QSplitter::splitterMoved,this,[this,key] {
            QSettings("iBeamLab","iBeamSim").setValue(key,saveState());
        });
    }

protected:
    QSplitterHandle *createHandle() override { return new GripHandle(orientation(),this); }
};

constexpr auto recentProjectsKey = "file/recentProjects";
constexpr qsizetype recentProjectLimit = 10;

void rememberProject(const fs::path &path) {
    const QFileInfo file(displayPath(path));
    auto name = file.canonicalFilePath();
    if (name.isEmpty())
        name = file.absoluteFilePath();
    QSettings settings("iBeamLab","iBeamSim");
    auto projects = settings.value(recentProjectsKey).toStringList();
    projects.removeAll(name);
    projects.prepend(name);
    if (projects.size() > recentProjectLimit)
        projects = projects.mid(0,recentProjectLimit);
    settings.setValue(recentProjectsKey,projects);
}

QString number(double value) { return QString::number(value,'g',10); }
void setYearColumn(QTreeWidget *tree,int column) {
    auto *header=tree->header();
    header->setStretchLastSection(false);
    header->setSectionResizeMode(column,QHeaderView::Fixed);
    header->resizeSection(column,header->fontMetrics().horizontalAdvance("0000")+18);
}
QString qtext(std::string_view text) { return QString::fromUtf8(text.data(),static_cast<qsizetype>(text.size())); }
std::string utf8Path(const fs::path &path) {
    const auto text = path.generic_u8string();
    return {text.begin(),text.end()};
}
QPushButton *button(QBoxLayout *row, const QString &label) {
    auto *control = new QPushButton(label);
    row->addWidget(control);
    return control;
}

QDoubleSpinBox *spin(double min, double max, double value, int decimals = 3) {
    auto *box = new QDoubleSpinBox;
    box->setRange(min,max);
    box->setDecimals(decimals);
    box->setValue(value);
    box->setKeyboardTracking(false);
    return box;
}

class CompositionItem final : public QTreeWidgetItem {
public:
    CompositionItem(QTreeWidget *table,const QString &symbol,const QString &fraction,
                    std::vector<ibeamcore::Isotope> isotopes)
        : QTreeWidgetItem(table,{symbol,fraction}) {
        setFlags(flags() | Qt::ItemIsEditable);
        setIsotopes(std::move(isotopes));
    }

    void setIsotopes(std::vector<ibeamcore::Isotope> value) {
        isotopes=std::move(value);
        setText(2,isotopes.empty() ? "Natural" : "Custom");
        QStringList abundances;
        for (const auto &isotope:isotopes)
            abundances << QString("%1%2 · %3%").arg(isotope.massNumber).arg(text(0),number(100*isotope.fraction));
        setToolTip(2,abundances.isEmpty() ? "Click to view natural abundances." : abundances.join('\n'));
    }

    std::vector<ibeamcore::Isotope> isotopes;
};

std::vector<ibeamcore::Isotope> defaultIsotopes(const QString &symbol) {
    const auto element=symbol.toStdString();
    if (!ibeamcore::natural_isotopes(element).empty())
        return {};
    return {{ibeamcore::isotope_data(element).front().massNumber,1.}};
}

void editIsotopes(QWidget *parent,CompositionItem &item) {
    const auto symbol=item.text(0);
    const auto element=symbol.toStdString();
    const auto known=ibeamcore::isotope_data(element);
    const auto natural=ibeamcore::natural_isotopes(element);
    QDialog dialog(parent);
    dialog.setWindowTitle(symbol+" isotope abundances");
    auto *layout=new QVBoxLayout(&dialog);
    auto *table=new QTableWidget(static_cast<int>(known.size()),2);
    table->setObjectName("isotopeAbundances");
    table->setHorizontalHeaderLabels({"Isotope","Abundance (%)"});
    table->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    table->verticalHeader()->hide();
    table->setEditTriggers(QAbstractItemView::CurrentChanged | QAbstractItemView::DoubleClicked |
                           QAbstractItemView::EditKeyPressed);
    for (int row=0;row<table->rowCount();++row) {
        auto *name=new QTableWidgetItem(QString::number(known[row].massNumber)+symbol);
        name->setFlags(name->flags() & ~Qt::ItemIsEditable);
        table->setItem(row,0,name);
        table->setItem(row,1,new QTableWidgetItem);
    }
    layout->addWidget(table);
    const auto populate=[&](std::span<const ibeamcore::Isotope> values) {
        for (int row=0;row<table->rowCount();++row) {
            const auto mass=known[row].massNumber;
            const auto value=std::find_if(values.begin(),values.end(),[mass](const auto &entry) {
                return entry.massNumber==mass;
            });
            table->item(row,1)->setText(QString::number(value==values.end() ? 0. : 100*value->fraction,'g',15));
        }
    };
    populate(item.isotopes.empty() ? natural : std::span<const ibeamcore::Isotope>(item.isotopes));
    if (natural.empty())
        layout->addWidget(new QLabel("Natural abundances are unavailable for "+symbol+"."));
    auto *actions=new QDialogButtonBox(QDialogButtonBox::Ok|QDialogButtonBox::Cancel);
    auto *reset=actions->addButton("Use natural abundances",QDialogButtonBox::ResetRole);
    reset->setEnabled(!natural.empty());
    layout->addWidget(actions);
    QObject::connect(reset,&QPushButton::clicked,&dialog,[&]{populate(natural);});
    QObject::connect(actions,&QDialogButtonBox::rejected,&dialog,&QDialog::reject);
    QObject::connect(actions,&QDialogButtonBox::accepted,&dialog,[&] {
        std::vector<ibeamcore::Isotope> values;
        double sum=0;
        for (int row=0;row<table->rowCount();++row) {
            bool ok=false;
            const auto percent=table->item(row,1)->text().toDouble(&ok);
            if (!ok || !std::isfinite(percent) || percent<0 || percent>100) {
                QMessageBox::warning(&dialog,"Isotope abundances","Enter an abundance between 0 and 100% in each row.");
                return;
            }
            if (percent>0)
                values.push_back({known[row].massNumber,percent/100.});
            sum+=percent/100.;
        }
        if (std::abs(sum-1.)>1e-6) {
            QMessageBox::warning(&dialog,"Isotope abundances","The abundances must add up to 100%.");
            return;
        }
        if (!natural.empty() && ibeamcore::same_isotopes(values,natural,1e-14))
            values.clear();
        else if (ibeamcore::same_isotopes(values,item.isotopes,1e-14))
            values=item.isotopes;
        item.setIsotopes(std::move(values));
        dialog.accept();
    });
    dialog.resize(410,std::clamp(124+table->rowCount()*29,230,520));
    dialog.exec();
}

class CompositionDelegate final : public QStyledItemDelegate {
public:
    using QStyledItemDelegate::QStyledItemDelegate;

    QWidget *createEditor(QWidget *parent,const QStyleOptionViewItem &option,
                          const QModelIndex &index) const override {
        return index.column()==1 ? QStyledItemDelegate::createEditor(parent,option,index) : nullptr;
    }
};

class LayerDialog final : public QDialog {
public:
    LayerDialog(const ibeamcore::Layer &initial, QWidget *parent) : QDialog(parent), layer(initial) {
        setWindowTitle("Layer properties");
        auto *form = new QFormLayout(this);
        auto *thickness = spin(0.,1e12,layer.thickness);
        auto *roughness = spin(0.,1e12,layer.roughness);
        auto *porosity = spin(0.,.999999,layer.porosityFraction,6);
        auto *pore = spin(0.,1e12,layer.poreDiameter);
        form->addRow("Areal thickness (10¹⁵ atoms/cm²)",thickness);
        form->addRow("Roughness FWHM (10¹⁵ atoms/cm²)",roughness);
        form->addRow("Porosity fraction",porosity);
        form->addRow("Pore diameter (10¹⁵ atoms/cm²)",pore);
        auto *table = new QTreeWidget;
        table->setObjectName("layerComposition");
        table->setItemDelegate(new CompositionDelegate(table));
        table->setHeaderLabels({"Element","Atomic fraction","Isotope fractions"});
        table->setRootIsDecorated(false);
        for (const auto &species : layer.species)
            new CompositionItem(table,qtext(species.element),QString::number(species.concentration,'g',17),
                                species.isotopes);
        form->addRow(table);
        const auto existingElements=[table](const QTreeWidgetItem *except) {
            QStringList result;
            for (int i=0;i<table->topLevelItemCount();++i) {
                const auto *item=table->topLevelItem(i);
                if (item!=except)
                    result.append(item->text(0));
            }
            return result;
        };
        const auto editComposition=[this,existingElements](QTreeWidgetItem *row,int column) {
            auto &item=*static_cast<CompositionItem *>(row);
            if (column==2) {
                editIsotopes(this,item);
                return;
            }
            if (column!=0)
                return;
            const auto previous=item.text(0);
            const auto element=chooseElement(this,previous,existingElements(row));
            if (!element.isEmpty() && element!=previous) {
                item.setText(0,element);
                item.setIsotopes(defaultIsotopes(element));
            }
        };
        connect(table,&QTreeWidget::itemClicked,this,[=](QTreeWidgetItem *row,int column) {
            if (column==2)
                editComposition(row,column);
        });
        connect(table,&QTreeWidget::itemDoubleClicked,this,[=](QTreeWidgetItem *row,int column) {
            if (column==0)
                editComposition(row,column);
        });
        auto *chooseWithKeyboard=new QShortcut(QKeySequence(Qt::Key_Space),table);
        chooseWithKeyboard->setContext(Qt::WidgetShortcut);
        connect(chooseWithKeyboard,&QShortcut::activated,this,[=] {
            if (auto *item=table->currentItem())
                editComposition(item,table->currentColumn());
        });
        auto *hint = new QLabel("Double-click an element or atomic fraction to edit it. Click an isotope entry to edit it.");
        hint->setWordWrap(true);
        form->addRow(hint);
        auto *tools = new QHBoxLayout;
        auto *add = button(tools,"Add element");
        auto *remove = button(tools,"Remove element");
        form->addRow(tools);
        connect(add,&QPushButton::clicked,this,[=,this] {
            const auto element=chooseElement(this,{},existingElements(nullptr));
            if (element.isEmpty())
                return;
            auto *item=new CompositionItem(table,element,"0",defaultIsotopes(element));
            table->setCurrentItem(item,1);
            table->editItem(item,1);
        });
        connect(remove,&QPushButton::clicked,this,[table] { delete table->currentItem(); });
        auto *fractions = new QHBoxLayout;
        auto *total = new QLabel;
        fractions->addWidget(total,1);
        auto *normalize = button(fractions,"Normalize fractions");
        normalize->setToolTip("Rescale all atomic fractions proportionally so they sum to one.");
        form->addRow(fractions);
        const auto fractionSum=[table] {
            double sum=0.;
            for (int i=0;i<table->topLevelItemCount();++i) {
                bool ok=false;
                const double value=table->topLevelItem(i)->text(1).toDouble(&ok);
                if (!ok || !std::isfinite(value) || value<0.)
                    return std::numeric_limits<double>::quiet_NaN();
                sum+=value;
            }
            return sum;
        };
        const auto updateTotal=[=] {
            const double sum=fractionSum();
            total->setText(std::isfinite(sum) ? "Atomic fraction sum: "+QString::number(sum,'g',12)
                                             : "Invalid atomic fractions");
            normalize->setEnabled(std::isfinite(sum) && sum>0. && std::abs(sum-1.)>1e-12);
        };
        connect(table,&QTreeWidget::itemChanged,this,updateTotal);
        connect(table->model(),&QAbstractItemModel::rowsInserted,this,updateTotal);
        connect(table->model(),&QAbstractItemModel::rowsRemoved,this,updateTotal);
        connect(normalize,&QPushButton::clicked,this,[=] {
            const double sum=fractionSum();
            if (!std::isfinite(sum) || sum<=0.)
                return;
            {
                const QSignalBlocker block(table);
                for (int i=0;i<table->topLevelItemCount();++i) {
                    auto *item=table->topLevelItem(i);
                    item->setText(1,QString::number(item->text(1).toDouble()/sum,'g',17));
                }
            }
            updateTotal();
        });
        updateTotal();
        auto *actions = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
        form->addRow(actions);
        connect(actions,&QDialogButtonBox::rejected,this,&QDialog::reject);
        connect(actions,&QDialogButtonBox::accepted,this,[=,this] {
            try {
                ibeamcore::Layer candidate{thickness->value(),roughness->value(),porosity->value(),pore->value(),{}};
                for (int i=0;i<table->topLevelItemCount();++i) {
                    const auto *item = static_cast<const CompositionItem *>(table->topLevelItem(i));
                    if (existingElements(item).contains(item->text(0),Qt::CaseInsensitive))
                        throw std::invalid_argument("Each element can appear only once per layer.");
                    bool ok = false;
                    ibeamcore::Species species{item->text(0).toStdString(),item->text(1).toDouble(&ok),item->isotopes};
                    if (!ok)
                        throw std::invalid_argument("Enter numeric atomic fractions");
                    candidate.species.push_back(std::move(species));
                }
                ibeamcore::Sample{{candidate},{}}.validate();
                layer = std::move(candidate);
                accept();
            } catch (const std::exception &error) {
                QMessageBox::warning(this,"Layer",QString::fromUtf8(error.what()));
            }
        });
        resize(490,400);
    }
    ibeamcore::Layer layer;
};

bool intervalDialog(QWidget *parent, double &lower, double &upper, double min, double max) {
    QDialog dialog(parent);
    dialog.setWindowTitle("Cross-section energy range");
    QFormLayout form(&dialog);
    auto *begin = spin(min,max,lower,6), *end = spin(min,max,upper,6);
    form.addRow("From (keV)",begin);
    form.addRow("To (keV)",end);
    auto *buttons = new QDialogButtonBox(QDialogButtonBox::Ok|QDialogButtonBox::Cancel);
    form.addRow(buttons);
    QObject::connect(buttons,&QDialogButtonBox::accepted,&dialog,[&] {
        if (end->value() <= begin->value()) {
            QMessageBox::warning(&dialog,"Energy range","The upper bound must exceed the lower bound.");
            return;
        }
        dialog.accept();
    });
    QObject::connect(buttons,&QDialogButtonBox::rejected,&dialog,&QDialog::reject);
    if (dialog.exec()!=QDialog::Accepted)
        return false;
    lower=begin->value(); upper=end->value();
    return true;
}
}

Window::Window(const fs::path &templateFile, const fs::path &initialFile)
    : project_(Project::open(initialFile.empty() ? templateFile : initialFile)), template_(templateFile),
      curves_(project_.spectra()) {
    if (initialFile.empty()) {
        project_.file.clear();
        project_.section({"setup","acquisition"}).insert_or_assign("particles_sr",1e12);
        auto &stopping=project_.section({"calculation","stopping"});
        stopping.insert_or_assign("electronic_model","ziegler_biersack");
        stopping.insert_or_assign("nuclear_model","tabulated");
        auto &straggling=project_.section({"calculation","straggling"});
        straggling.insert_or_assign("model","chu_yang");
        straggling.insert_or_assign("nuclear_model","bohr");
        project_.section({"calculation","scattering"}).insert_or_assign("multiple_scattering_small_angle_model","Amsel");
    }
    auto *menus=new MainMenuBar(this);
    setMenuBar(menus);
    auto *file = menus->addIconMenu("&File",QStyle::SP_FileIcon);
    auto *openAction=file->addAction("&Open…",QKeySequence::Open,this,[this]{open();});
    recentFilesMenu_ = file->addMenu("Open &Recent");
    recentFilesMenu_->setToolTipsVisible(true);
    connect(recentFilesMenu_,&QMenu::aboutToShow,this,[this]{refreshRecentFiles();});
    auto *importAction=file->addAction("Add &experimental spectrum…",this,[this]{readMeasured();});
    auto *saveAction=file->addAction("&Save",QKeySequence::Save,this,[this]{save(false);});
    file->addAction("Save &As…",QKeySequence::SaveAs,this,[this]{save(true);});
    auto *view = menus->addIconMenu("&View",QStyle::SP_DesktopIcon);
    auto *dark = view->addAction("Dark mode");
    dark->setCheckable(true);
    dark->setChecked(darkMode());
    connect(dark,&QAction::toggled,this,[](bool enabled) { setDarkMode(enabled); });
    auto *scales = view->addMenu("Window scaling");
    auto *scaleChoices = new QActionGroup(scales);
    for (const int percent : {75, 90, 100, 110, 125, 150, 175}) {
        auto *action = scales->addAction(QString::number(percent)+"%");
        scaleChoices->addAction(action);
        action->setCheckable(true);
        action->setChecked(percent==windowScale());
        connect(action,&QAction::triggered,this,[this,percent] {
            if (percent==windowScale())
                return;
            setWindowScale(percent);
            statusBar()->showMessage("Window scaling saved. Restart iBeamSim to apply it.",10000);
        });
    }
    auto *calculate = menus->addIconMenu("&Calculate",QStyle::SP_MediaPlay);
    simulateAction_ = calculate->addAction("&Calculate spectrum",QKeySequence(Qt::Key_F6),this,[this]{simulate();});
    startFitAction_=calculate->addAction("Start fit",QKeySequence(Qt::Key_F7),this,[this]{startFit();});
    uncertaintyAction_=calculate->addAction("Calculate uncertainty",this,[this]{startUncertainty();});
    stopCalculationAction_=calculate->addAction("Stop calculation",this,[this]{stopCalculation();});
    stopCalculationAction_->setEnabled(false);
    auto *tools=new QToolBar("Project and calculation",this);
    tools->setObjectName("projectCalculationTools");
    tools->setAllowedAreas(Qt::LeftToolBarArea);
    tools->setMovable(false);
    tools->setFloatable(false);
    tools->setIconSize(QSize(28,28));
    tools->setToolButtonStyle(Qt::ToolButtonIconOnly);
    tools->setStyleSheet("QToolBar#projectCalculationTools { spacing: 9px; padding: 8px 5px; }"
                         "QToolBar#projectCalculationTools QToolButton { padding: 6px; }");
    addToolBar(Qt::LeftToolBarArea,tools);
    const auto addTool=[&](QAction *action,const QIcon &icon,const QString &label) {
        action->setIcon(icon);
        action->setToolTip(label);
        tools->addAction(action);
    };
    addTool(openAction,style()->standardIcon(QStyle::SP_DialogOpenButton),"Open");
    addTool(saveAction,style()->standardIcon(QStyle::SP_DialogSaveButton),"Save");
    addTool(importAction,toolIcon(ToolGlyph::importSpectrum),"Add experimental spectrum");
    tools->addSeparator();
    addTool(simulateAction_,toolIcon(ToolGlyph::calculate),"Calculate spectrum");
    addTool(startFitAction_,toolIcon(ToolGlyph::fit),"Fit");
    addTool(uncertaintyAction_,toolIcon(ToolGlyph::uncertainty),"Uncertainty analysis");
    addTool(stopCalculationAction_,style()->standardIcon(QStyle::SP_MediaStop),"Stop calculation");
    tools->addSeparator();
    sampleViewAction_=new QAction("Switch sample view",this);
    sampleViewAction_->setCheckable(true);
    addTool(sampleViewAction_,toolIcon(ToolGlyph::sampleView),"Show depth profile");
    auto *toolbarSpace=new QWidget(tools);
    toolbarSpace->setSizePolicy(QSizePolicy::Preferred,QSizePolicy::Expanding);
    tools->addWidget(toolbarSpace);
    auto *logAction=new QAction("Log",this);
    addTool(logAction,toolIcon(ToolGlyph::log),"Show log");
    connect(logAction,&QAction::triggered,this,[this]{showLog();});
    connect(&uncertaintyJob_,&QFutureWatcher<void>::finished,this,[this]{finishUncertainty();});
    auto *about = menus->addIconMenu("&About",QStyle::SP_MessageBoxInformation);
    about->addAction("About iBeamSim",this,[this] {
        showAbout(this);
    });
    auto *updates=about->addAction("Check for updates…");
    connect(updates,&QAction::triggered,this,[this,updates]{checkForUpdates(this,updates);});
    about->addAction("Documentation",this,[this]{openDocumentation(this);});
    connect(&catalogJob_,&QFutureWatcher<Catalog>::finished,this,[this] {
        auto scanned = catalogJob_.future().takeResult();
        const bool cancelled = stopScan_ && *stopScan_;
        stopScan_.reset();
        if (scanProgress_) {
            scanProgress_->hide();
            scanProgress_->deleteLater();
            scanProgress_=nullptr;
        }
        const auto folder=qtext(catalogProject().section({"calculation","cross_section"})["r33_folder"].value_or(std::string{}));
        if (folder!=catalogScanFolder_)
            return;
        catalog_=std::move(scanned);
        if (cancelled)
            catalog_.entries.clear();
        catalogStatus_->setText(cancelled ? "Scan cancelled" :
            QString("%1 supported tables · %2 skipped").arg(catalog_.entries.size()).arg(catalog_.diagnostics.size()));
        for (const auto &diagnostic:catalog_.diagnostics)
            appendLog("Warning",diagnostic);
        diagnostics_->setEnabled(!catalog_.diagnostics.empty());
        refreshCatalog();
    });
    connect(&catalogJob_,&QFutureWatcher<Catalog>::progressRangeChanged,this,[this](int min,int max) {
        if (scanProgress_)
            scanProgress_->setRange(min,max);
    });
    connect(&catalogJob_,&QFutureWatcher<Catalog>::progressValueChanged,this,[this](int value) {
        if (scanProgress_)
            scanProgress_->setValue(value);
    });
    connect(&edgeJob_,&QFutureWatcher<EdgeResult>::finished,this,[this] {
        edgeInFlight_=false;
        auto result=edgeJob_.future().takeResult();
        if (!elementEdges_->isChecked())
            return;
        if (result.request!=edgeRequest_) {
            refreshSurfaceEdges();
            return;
        }
        plot_->setSurfaceEdges(std::move(result.edges));
        elementEdges_->setToolTip(result.error.isEmpty()
            ? "Nominal surface energies. Right-click the plot to show isotope edge labels."
            : result.error);
    });
    connect(&simulationJob_,&QFutureWatcher<Simulation>::finished,this,[this] {
        auto output = simulationJob_.future().takeResult();
        const bool cancelled=simulationStop_->stop_requested();
        simulationStop_.reset();
        stopCalculationAction_->setEnabled(false);
        running_ = false;
        simulateAction_->setEnabled(true);
        startFitAction_->setEnabled(true);
        uncertaintyAction_->setEnabled(true);
        if (cancelled) {
            plotStatus_->setText("Calculation stopped");
            appendLog("Info",plotStatus_->text());
            return;
        }
        if (!output.error.isEmpty()) {
            error(output.error);
            plotStatus_->setText("Simulation failed");
            return;
        }
        if (runningRevision_ != revision_) {
            plotStatus_->setText("Inputs changed during simulation · press F6 to run again");
            return;
        }
        std::erase_if(curves_,[](const auto &entry){return entry.first.ends_with("-Contribution");});
        if (!output.result.spectra.empty())
            curves_["Simulated"] = std::move(output.result.spectra.front().counts);
        for (auto &entry : output.result.elemental_spectra)
            curves_[entry.element+"-Contribution"] = std::move(entry.counts);
        dirty_ = true;
        refreshTitle();
        refreshPlot();
        QString status="Simulation complete";
        if (!output.result.probed_depths.empty())
            status+=" · Max probed depth "+number(*std::max_element(output.result.probed_depths.begin(),
                output.result.probed_depths.end()))+" × 10¹⁵ atoms/cm²";
        if (const auto score=simulationFitScore(); !score.isEmpty())
            status+=" · "+score;
        for (const auto &diagnostic:output.result.diagnostics)
            if (diagnostic.severity==ibeamsim::DiagnosticSeverity::warning) {
                simulationWarnings_ << qtext(diagnostic.message);
                appendLog("Warning",qtext(diagnostic.message));
            }
        if (!simulationWarnings_.empty()) {
            plotWarnings_->setText(simulationWarnings_.size()==1 ? "1 cross-section warning…"
                : QString("%1 cross-section warnings…").arg(simulationWarnings_.size()));
            plotWarnings_->show();
        }
        plotStatus_->setText(status);
        plotStatus_->setToolTip(status);
        appendLog("Info",status);
    });
    uncertaintyReport_=readUncertaintyReport(project_);
    buildUi();
    resize(1390,880);
    setMinimumSize(900,600);
    const QSettings preferences("iBeamLab","iBeamSim");
    if (const auto geometry=preferences.value("window/geometry").toByteArray();!geometry.isEmpty())
        restoreGeometry(geometry);
    if (!initialFile.empty()) {
        rememberProject(project_.file);
        prepareProjectCatalog();
    }
}

Window::~Window() {
    if (stopScan_)
        *stopScan_ = true;
    catalogJob_.waitForFinished();
    simulationJob_.waitForFinished();
    stopCalculation();
    fitJob_.waitForFinished();
    uncertaintyJob_.waitForFinished();
}

void Window::buildUi() {
    auto *main = new GripSplitter(Qt::Horizontal);
    settings_ = new QTabWidget;
    settings_->setUsesScrollButtons(false);
    settings_->setElideMode(Qt::ElideRight);
    settings_->addTab(buildSettings(false),"Setup");
    settings_->addTab(buildSettings(true),"Calculation");
    settings_->addTab(buildFitting(),"Fitting");
    settings_->addTab(buildOptimizerSettings(),"Optimizer");
    settings_->addTab(buildUncertainty(),"Uncertainty");
    settings_->setMinimumWidth(365);
    auto *right = new GripSplitter(Qt::Vertical);
    right->addWidget(buildSample());
    right->addWidget(buildPlot());
    right->setStretchFactor(1,1);
    right->setSizes({235,580});
    right->rememberSizes("sampleSpectra");
    main->addWidget(settings_);
    main->addWidget(right);
    main->setStretchFactor(1,1);
    main->setSizes({390,1000});
    main->setChildrenCollapsible(false);
    main->rememberSizes("settingsWorkspace");
    auto *old = takeCentralWidget();
    setCentralWidget(main);
    delete old;
    refreshLayers();
    refreshCatalog();
    refreshPlot();
    refreshTitle();
}

QWidget *Window::buildSettings(bool calculation) {
    auto *scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    auto *page = new QWidget;
    auto *layout = new QVBoxLayout(page);
    layout->setContentsMargins(12,9,12,12);
    scroll->setWidget(page);
    auto group = [&](const QString &title, const char *tone) {
        auto *box = new QGroupBox(title);
        box->setProperty("settingsTone",tone);
        auto *form = new QFormLayout(box);
        form->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
        layout->addWidget(box);
        return form;
    };
    auto field = [&](QFormLayout *form, const QString &label, Key path, const char *key,
                     const QString &initial, QStringList choices = {}, bool numeric = true,
                     bool integerChoice = false) -> QWidget * {
        auto &table = project_.section(path);
        if (!choices.empty()) {
            auto *editor = new QComboBox;
            editor->addItems(choices);
            editor->setCurrentText(integerChoice ? QString::number(table[key].value_or(initial.toInt()))
                                                 : qtext(table[key].value_or(initial.toStdString())));
            connect(editor,&QComboBox::currentTextChanged,this,[this,&table,key,integerChoice](const QString &value) {
                if (integerChoice)
                    table.insert_or_assign(key,value.toInt());
                else
                    table.insert_or_assign(key,value.toStdString());
                changed();
            });
            form->addRow(label,editor);
            return editor;
        } else {
            const auto value = numeric ? (table.contains(key)
                                           ? QString::number(table[key].value_or(0.),'g',calculation ? 10 : 16)
                                           : initial)
                                       : qtext(table[key].value_or(initial.toStdString()));
            auto *editor = new QLineEdit(value);
            editor->setProperty("configField",true);
            if (!calculation)
                editor->setProperty("setupKey",QString::fromLatin1(key));
            connect(editor,&QLineEdit::editingFinished,this,[this,&table,key,editor,numeric,calculation] {
                const auto text = editor->text().trimmed();
                bool ok = false;
                const auto value = text.toDouble(&ok);
                const bool valid = !numeric || text.isEmpty() || (ok && std::isfinite(value));
                editor->setProperty("invalidField",!valid);
                editor->setStyleSheet(valid ? "" : "border: 1px solid #b43e43;");
                if (!valid)
                    return;
                if (text.isEmpty()) {
                    if (!table.erase(key))
                        return;
                } else if (numeric) {
                    if (table[key].value<double>() == value)
                        return;
                    table.insert_or_assign(key,value);
                } else {
                    if (table[key].value<std::string>() == text.toStdString())
                        return;
                    table.insert_or_assign(key,text.toStdString());
                }
                if (std::string_view(key)=="scattering_angle_deg" && angle_)
                    angle_->setValue(value);
                if (!calculation && std::string_view(key)=="particles_sr")
                    table.erase("incident_particles");
                if (!calculation)
                    refreshFitParameters();
                changed();
            });
            form->addRow(label,editor);
            return editor;
        }
    };
    auto setFieldEnabled=[](QFormLayout *form,QWidget *editor,bool enabled) {
        editor->setEnabled(enabled);
        form->labelForField(editor)->setEnabled(enabled);
    };
    if (!calculation) {
        auto *beam=group("Beam","beam");
        auto &beamData=project_.section({"setup","beam"});
        auto *projectile=new QPushButton(qtext(beamData["particle"].value_or(std::string("1H"))));
        projectile->setObjectName("beamProjectile");
        projectile->setToolTip("Choose an element and isotope for the beam.");
        beam->addRow("Projectile",projectile);
        connect(projectile,&QPushButton::clicked,this,[this,projectile,&beamData] {
            const auto value=chooseProjectile(this,projectile->text());
            if (value.isEmpty() || value==projectile->text())
                return;
            projectile->setText(value);
            beamData.insert_or_assign("particle",value.toStdString());
            refreshFitParameters();
            changed();
        });
        field(beam,"Energy (keV)",{"setup","beam"},"energy_kev","2000");
        field(beam,"Spread FWHM (keV)",{"setup","beam"},"energy_spread_fwhm_kev","0");
        auto *geometry=group("Geometry","geometry");
        field(geometry,QStringLiteral("\u03B1  Incidence (\u00B0)"),{"setup","geometry"},"incidence_angle_deg","0")
            ->setToolTip("Angle between the incoming beam and the inward sample normal.");
        field(geometry,QStringLiteral("\u03B2  Exit (\u00B0)"),{"setup","geometry"},"exit_angle_deg","0")
            ->setToolTip("Angle between the outgoing particle and the outward sample normal.");
        field(geometry,QStringLiteral("\u03B8  Scattering (\u00B0)"),{"setup","geometry"},"scattering_angle_deg","180")
            ->setToolTip("Angle between the incoming and outgoing trajectories.");
        auto *detectorGeometry=new QPushButton(QStringLiteral("Detector Geometry\u2026"));
        detectorGeometry->setObjectName("detectorGeometry");
        geometry->addRow(detectorGeometry);
        connect(detectorGeometry,&QPushButton::clicked,this,[this]{editDetectorGeometry();});
        auto *detector=group("Detector","detector");
        field(detector,"Solid angle (sr)",{"setup","detector"},"solid_angle_sr","");
        field(detector,"Resolution FWHM (keV)",{"setup","detector"},"resolution_fwhm_kev","0");
        field(detector,"Offset (keV)",{"setup","detector","calibration"},"offset_kev","0");
        field(detector,"Linear (keV/channel)",{"setup","detector","calibration"},"linear_kev_per_channel","1");
        field(detector,"Quadratic (keV/channel²)",{"setup","detector","calibration"},"quadratic_kev_per_channel2","0");
        field(detector,"Calibration",{"setup","detector","calibration"},"convention","channel_centers",{"channel_centers","channel_lower_edges"});
        auto *foil=new QPushButton("Edit foil…");
        detector->addRow(foil);
        connect(foil,&QPushButton::clicked,this,[this]{editFoil();});
        auto *dose=group("Exposure","exposure");
        auto *particlesSr=field(dose,"Particles·sr",{"setup","acquisition"},"particles_sr","0");
        const auto &acquisition=std::as_const(project_).section({"setup","acquisition"});
        if (const auto particles=acquisition["incident_particles"].value<double>()) {
            const auto solidAngle=std::as_const(project_).section({"setup","detector"})["solid_angle_sr"].value_or(0.);
            qobject_cast<QLineEdit *>(particlesSr)->setText(QString::number(*particles*solidAngle,'g',16));
        }
        field(dose,"Real time (s)",{"setup","acquisition"},"real_time_s","0");
        field(dose,"Live time (s)",{"setup","acquisition"},"live_time_s","0");
    } else {
        layout->addWidget(buildCatalog());
        auto *transport=group("Transport","transport");
        field(transport,"Cutoff (keV)",{"calculation","transport"},"cutoff_kev","10");
        auto &transportData = project_.section({"calculation","transport"});
        auto *order = new QSpinBox;
        order->setRange(0, std::numeric_limits<int>::max());
        order->setValue(static_cast<int>(std::min(
            transportData["cumulant_perturbation_order"].value_or(ibeamsim::TransportSettings::defaultCumulantPerturbationOrder),
            static_cast<unsigned>(std::numeric_limits<int>::max()))));
        order->setObjectName("cumulantPerturbationOrder");
        order->setToolTip("Order of the expansion in the energy dependence of stopping and microscopic rates.");
        order->setKeyboardTracking(false);
        transport->addRow("Cumulant perturbation order",order);
        auto *retained = new QComboBox;
        retained->addItem("Auto",0);
        for (int count : {2,3,4})
            retained->addItem(QString::number(count),count);
        retained->setCurrentIndex(std::max(0,retained->findData(transportData["retained_cumulants"].value_or(0))));
        retained->setObjectName("retainedCumulants");
        retained->setToolTip("Auto follows detector reconstruction: 2 for Gaussian, 3 for two-piece normal, 4 for Gaussian mixture.");
        transport->addRow("Retained cumulants",retained);
        field(transport,"Microscopic third-cumulant rate",{"calculation","transport"},"microscopic_third_rate",
              "free_electron",{"free_electron","zero"});
        field(transport,"Detected product",{"calculation"},"detected_product","scattered_projectile",{"scattered_projectile","target_recoil"});
        for (auto direction : {"incident","outgoing"}) {
            const auto title=QString::fromLatin1(direction);
            auto *mode=qobject_cast<QComboBox *>(field(transport,title+" mode",{"calculation","transport",direction},"mode","adaptive",{"adaptive","fixed"}));
            auto *adaptive=field(transport,title+" adaptive max. (keV)",{"calculation","transport",direction},"adaptive_max_energy_loss_kev",
                  direction==std::string_view("incident") ? "12" : "32");
            auto *fixed=field(transport,title+" fixed loss (keV)",{"calculation","transport",direction},"fixed_energy_loss_kev","2");
            const auto update=[=](const QString &value) {
                setFieldEnabled(transport,adaptive,value=="adaptive");
                setFieldEnabled(transport,fixed,value=="fixed");
            };
            connect(mode,&QComboBox::currentTextChanged,page,update);
            update(mode->currentText());
        }
        auto *stopping=group("Stopping","stopping");
        auto &stoppingData=project_.section({"calculation","stopping"});
        const auto activeModel=stoppingData["electronic_model"].value_or(std::string("none"));
        auto *models=new QComboBox;
        models->addItem("Andersen/Ziegler","andersen_ziegler");
        models->addItem("Ziegler/Biersack","ziegler_biersack");
        models->addItem("ZB+KKK","zb_kkk");
        models->addItem("DPASS","dpass");
        models->addItem("SRIM","srim");
        if (auto *item=qobject_cast<QStandardItemModel *>(models->model())->item(3)) {
            item->setEnabled(false);
            item->setToolTip("DPASS stopping data are not installed.");
        }
        if (const int index=models->findData(qtext(activeModel));index>=0) {
            models->setCurrentIndex(index);
        } else {
            models->addItem(activeModel=="elemental_table" ? "Project stopping table" : "None (project setting)",
                            qtext(activeModel));
            models->setCurrentIndex(models->count()-1);
        }
        stopping->addRow("Electronic",models);
        connect(models,&QComboBox::currentIndexChanged,this,[this,&stoppingData,models] {
            stoppingData.insert_or_assign("electronic_model",models->currentData().toString().toStdString());
            changed();
        });
        auto folder=qtext(stoppingData["srim_folder"].value_or(std::string{}));
        const QSettings preferences("iBeamLab","iBeamSim");
        const auto remembered=preferences.value(srimFolderKey).toString();
        if ((project_.file.empty() || !isSrimInstallation(folder)) && isSrimInstallation(remembered)) {
            folder=remembered;
            stoppingData.insert_or_assign("srim_folder",folder.toStdString());
        }
        auto *srimFolder=new SrimFolderEdit(QDir::toNativeSeparators(folder));
        srimFolder->setObjectName("srimInstallationFolder");
        srimFolder->setPlaceholderText("Double-click to choose a folder");
        srimFolder->setToolTip("Double-click to choose the SRIM installation folder.");
        stopping->addRow("SRIM installation folder",srimFolder);
        const auto updateSrim=[=] {
            setFieldEnabled(stopping,srimFolder,models->currentData().toString()=="srim");
        };
        connect(models,&QComboBox::currentIndexChanged,page,updateSrim);
        const auto storeSrimFolder=[this,srimFolder,&stoppingData](QString directory) {
            directory=directory.trimmed();
            if (!directory.isEmpty() && QDir::isRelativePath(directory)) {
                const QDir base(project_.file.empty() ? QDir::currentPath() : displayPath(project_.file.parent_path()));
                directory=base.absoluteFilePath(directory);
            }
            if (!directory.isEmpty())
                directory=QDir::cleanPath(directory);
            srimFolder->setText(QDir::toNativeSeparators(directory));
            if (isSrimInstallation(directory)) {
                QSettings settings("iBeamLab","iBeamSim");
                settings.setValue(srimFolderKey,directory);
            }
            const auto value=directory.toStdString();
            if (stoppingData["srim_folder"].value_or(std::string{})==value)
                return;
            if (value.empty())
                stoppingData.erase("srim_folder");
            else
                stoppingData.insert_or_assign("srim_folder",value);
            changed();
        };
        connect(srimFolder,&QLineEdit::editingFinished,this,[srimFolder,storeSrimFolder] {
            storeSrimFolder(srimFolder->text());
        });
        srimFolder->browse=[this,srimFolder,storeSrimFolder] {
            const QSettings settings("iBeamLab","iBeamSim");
            const auto current=srimFolder->text();
            const auto start=QDir(current).exists() && !current.isEmpty() ? current :
                settings.value(srimFolderKey,QStringLiteral("C:/SRIM")).toString();
            const auto directory=QFileDialog::getExistingDirectory(this,"Select SRIM installation",start);
            if (directory.isEmpty())
                return;
            if (!isSrimInstallation(directory)) {
                error("Select the SRIM installation folder containing SR Module and Data.");
                return;
            }
            storeSrimFolder(directory);
        };
        updateSrim();
        field(stopping,"Nuclear",{"calculation","stopping"},"nuclear_model","none",{"none","tabulated"});
        auto *spread=group("Straggling","straggling");
        geometricalStraggling_=new QCheckBox("Geometrical straggling");
        geometricalStraggling_->setToolTip("Broadening from finite beam and aperture sizes. Set sizes in Detector Geometry.");
        spread->addRow(geometricalStraggling_);
        refreshGeometricalStraggling();
        connect(geometricalStraggling_,&QCheckBox::toggled,this,[this](bool enabled) {
            project_.section({"calculation","straggling"}).insert_or_assign("geometrical",enabled);
            changed();
        });
        field(spread,"Straggling",{"calculation","straggling"},"model","none",{"none","bohr","chu","chu_yang"});
        field(spread,"Nuclear variance",{"calculation","straggling"},"nuclear_model","none",{"none","bohr"});
        auto *weighting=new QComboBox;
        weighting->setObjectName("crossSectionWeighting");
        weighting->addItem("Fast",QStringLiteral("fast"));
        weighting->addItem("Gaussian Analytic",QStringLiteral("gaussian_analytic"));
        weighting->addItem("Gaussian Lookup",QStringLiteral("gaussian_lookup"));
        weighting->setToolTip("Use the incident energy distribution to calculate reaction yield and energy spread");
        const auto weightingKey=qtext(project_.section({"calculation","cross_section"})["weighting"]
                                          .value_or(std::string("fast")));
        weighting->setCurrentIndex(std::max(0,weighting->findData(weightingKey)));
        spread->addRow("Cross-section weighting",weighting);
        connect(weighting,&QComboBox::currentIndexChanged,this,[this,weighting](int) {
            project_.section({"calculation","cross_section"}).insert_or_assign(
                "weighting",weighting->currentData().toString().toStdString());
            changed();
        });
        auto *scattering=group("Multiple scattering","scattering");
        field(scattering,"Small-angle model",{"calculation","scattering"},"multiple_scattering_small_angle_model","None",{"None","Amsel","Szilagyi"});
        auto *response=group("Detector response and pileup","response");
        auto *reconstruction = qobject_cast<QComboBox *>(field(response,"Reconstruction",
            {"calculation","detector_response"},"reconstruction","gaussian",
            {"gaussian","two_piece_normal","gaussian_mixture"}));
        const auto updateReconstruction = [=](bool gaussianOnly) {
            const auto mixture = reconstruction->findText("gaussian_mixture");
            if (gaussianOnly && mixture >= 0) {
                if (reconstruction->currentIndex() == mixture)
                    reconstruction->setCurrentText("gaussian");
                reconstruction->removeItem(mixture);
            } else if (!gaussianOnly && mixture < 0) {
                reconstruction->addItem("gaussian_mixture");
            }
        };
        connect(order,&QSpinBox::valueChanged,this,[this,&transportData](int selected) {
            transportData.insert_or_assign("cumulant_perturbation_order",selected);
            changed();
        });
        connect(retained,&QComboBox::currentIndexChanged,this,[this,&transportData,retained,updateReconstruction](int) {
            const int count = retained->currentData().toInt();
            if (count)
                transportData.insert_or_assign("retained_cumulants",count);
            else
                transportData.insert_or_assign("retained_cumulants","auto");
            updateReconstruction(count == 2);
            changed();
        });
        updateReconstruction(retained->currentData().toInt() == 2);
        field(response,"Group width / detector FWHM",{"calculation","detector_response"},
              "group_width_fwhm_fraction","0.4");
        auto *pileup=qobject_cast<QComboBox *>(field(response,"Pileup",{"calculation","pileup"},"model","pair_sum",
                                                   {"none","pair_sum","accurate"}));
        pileup->setToolTip(tr("Accurate pileup assumes ADC pulse heights are proportional to one-based channel numbers."));
        auto *resolvingTime=field(response,"Resolving time (s)",{"calculation","pileup"},"resolving_time_s",
                                  number(defaultResolvingTimeS));
        auto *riseTime=field(response,"Pulse rise time (s)",{"calculation","pileup"},"pulse_rise_time_s","1e-6");
        auto &pileupData=project_.section({"calculation","pileup"});
        const auto option=[&](const QString &label,const char *key) {
            auto *check=new QCheckBox;
            check->setChecked(pileupData[key].value_or(true));
            response->addRow(label,check);
            connect(check,&QCheckBox::toggled,this,[this,key](bool enabled) {
                project_.section({"calculation","pileup"}).insert_or_assign(key,enabled);
                changed();
            });
            return check;
        };
        auto *rejector=option("Pileup rejector","reject_overlaps");
        auto *liveCorrection=option("Live-time correction","live_time_correction");
        const auto updatePileup=[=] {
            const auto value=pileup->currentText();
            const bool accurate=value=="accurate";
            setFieldEnabled(response,resolvingTime,value=="pair_sum" || (accurate && rejector->isChecked()));
            setFieldEnabled(response,riseTime,accurate);
            setFieldEnabled(response,rejector,accurate);
            setFieldEnabled(response,liveCorrection,accurate);
        };
        connect(pileup,&QComboBox::currentTextChanged,page,updatePileup);
        connect(rejector,&QCheckBox::toggled,page,updatePileup);
        updatePileup();
    }
    layout->addStretch();
    return scroll;
}

void Window::lockAnalysisEditors(bool locked) {
    setFitParametersReadOnly(locked);
    if (!locked) {
        for (const auto &editor : analysisLockedEditors_)
            if (editor)
                editor->setEnabled(true);
        analysisLockedEditors_.clear();
        fitRegions_->setFocusPolicy(Qt::StrongFocus);
        for (auto *button : layerEditButtons_)
            button->setEnabled(true);
        return;
    }
    const auto disable = [this](QWidget *editor) {
        if (editor->isEnabled()) {
            analysisLockedEditors_.append(editor);
            editor->setEnabled(false);
        }
    };
    for (auto *editor : settings_->findChildren<QWidget *>()) {
        if (editor->window() != this)
            continue;
        if (auto *table = qobject_cast<QTableWidget *>(editor)) {
            if (table==fitParameters_)
                continue;
            // Keep the table's headers and scroll bars available.
            disable(table->viewport());
            table->clearFocus();
            table->setFocusPolicy(Qt::NoFocus);
        } else if (qobject_cast<QLineEdit *>(editor) || qobject_cast<QComboBox *>(editor) ||
                   qobject_cast<QAbstractSpinBox *>(editor) || qobject_cast<QAbstractButton *>(editor)) {
            if (!qobject_cast<QTabBar *>(editor->parentWidget()) &&
                !qobject_cast<QScrollBar *>(editor->parentWidget()) && editor != uncertaintyReportButton_)
                disable(editor);
        }
    }
    for (auto *button : layerEditButtons_)
        button->setEnabled(false);
}

QWidget *Window::buildSample() {
    auto *panel = new QGroupBox("Sample");
    panel->setObjectName("samplePanel");
    auto *layout = new QHBoxLayout(panel);
    layout->setContentsMargins(5,4,5,5);
    auto *pages=new QStackedWidget;
    stack_ = new StackView;
    depthProfile_=new SpectrumView;
    depthProfile_->setDepthProfile({});
    pages->addWidget(stack_);
    pages->addWidget(depthProfile_);
    layout->addWidget(pages,1);
    const auto index=QSettings("iBeamLab","iBeamSim").value("view/depthProfile",false).toBool() ? 1 : 0;
    pages->setCurrentIndex(index);
    const auto setView=[pages](int current) {
        pages->setCurrentIndex(current);
        QSettings("iBeamLab","iBeamSim").setValue("view/depthProfile",current==1);
    };
    const auto updateSampleViewAction=[this](int current) {
        sampleViewAction_->setChecked(current==1);
        sampleViewAction_->setToolTip(current==1 ? "Show schematic" : "Show depth profile");
    };
    updateSampleViewAction(index);
    connect(pages,&QStackedWidget::currentChanged,pages,updateSampleViewAction);
    connect(sampleViewAction_,&QAction::triggered,pages,[pages,setView]{setView(1-pages->currentIndex());});
    stack_->showDepthProfile=[setView]{setView(1);};
    depthProfile_->showSchematic=[setView]{setView(0);};
    auto *side = new QVBoxLayout;
    layout->addLayout(side,1);
    layerList_ = new QListWidget;
    layerList_->setAlternatingRowColors(true);
    layerList_->setIconSize(QSize(66,13));
    side->addWidget(layerList_,1);
    auto *actions = new QHBoxLayout;
    side->addLayout(actions);
    auto *add = button(actions,"Add layer");
    auto *edit = button(actions,"Edit");
    auto *remove = button(actions,"Remove");
    auto *up = button(actions,"↑");
    auto *down = button(actions,"↓");
    layerEditButtons_ = {add,edit,remove,up,down};
    up->setToolTip("Move toward the surface");
    down->setToolTip("Move toward the substrate");
    connect(layerList_,&QListWidget::currentRowChanged,stack_,&StackView::select);
    stack_->picked=[this](int index){layerList_->setCurrentRow(index);};
    connect(add,&QPushButton::clicked,this,[this]{editLayer(1);});
    connect(edit,&QPushButton::clicked,this,[this]{editLayer(0);});
    connect(remove,&QPushButton::clicked,this,[this]{editLayer(-1);});
    connect(up,&QPushButton::clicked,this,[this]{editLayer(-2);});
    connect(down,&QPushButton::clicked,this,[this]{editLayer(2);});
    connect(layerList_,&QListWidget::itemDoubleClicked,this,[this]{editLayer(0);});
    layerList_->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(layerList_,&QListWidget::customContextMenuRequested,this,[this](const QPoint &position) {
        const auto *item=layerList_->itemAt(position);
        const int row=item ? layerList_->row(item) : -1;
        if (row>=0)
            layerList_->setCurrentRow(row);
        QMenu menu(layerList_);
        auto *copy=menu.addAction("Copy Layer");
        auto *paste=menu.addAction("Paste Layer");
        copy->setEnabled(row>=0);
        paste->setEnabled(!running_ && copiedLayer_.has_value());
        const auto *action=menu.exec(layerList_->viewport()->mapToGlobal(position));
        if (!action)
            return;
        auto *layers=project_.section({"sample"})["layers"].as_array();
        if (!layers)
            return;
        if (action==copy) {
            copiedLayer_=*(*layers)[row].as_table();
        } else if (action==paste) {
            const auto index=row>=0 ? row+1 : static_cast<int>(layers->size());
            layers->insert(layers->cbegin()+index,*copiedLayer_);
            remapFitLayers(index,1);
            refreshLayers(index);
            changed();
        }
    });
    return panel;
}

void Window::refreshLayers(int keep,bool refreshParameters) {
    const auto layers=readLayers(project_.section({"sample"}));
    layerList_->clear();
    int index=0;
    for (const auto &layer:layers) {
        QStringList composition;
        for (const auto &species:layer.species)
            composition << qtext(species.element)+" "+number(100.*species.concentration)+"%";
        auto *item=new QListWidgetItem(QString("%1   ·   %2   ·   %3")
            .arg(index+1).arg(number(layer.thickness),composition.join("  ")),layerList_);
        QPixmap swatch(13,13);
        swatch.fill(layerColor(index));
        QPixmap bar(66,13);
        bar.fill(Qt::transparent);
        QPainter colorBar(&bar);
        colorBar.fillRect(0,0,13,13,layerColor(index));
        double left=17.;
        for (const auto &species:layer.species) {
            const double width=49.*species.concentration;
            const auto color=QColor::fromHsv((ibeamcore::atomic_number(species.element)*47)%360,112,205);
            colorBar.fillRect(QRectF(left,3.,width,7.),color);
            left+=width;
        }
        colorBar.end();
        swatch=std::move(bar);
        item->setIcon(QIcon(swatch));
        item->setToolTip(composition.join(" · "));
        ++index;
    }
    stack_->setLayers(layers,project_.section({"sample"}).contains("foil"));
    refreshDepthProfile(layers);
    layerList_->setCurrentRow(std::clamp(keep,0,std::max(0,index-1)));
    if (refreshParameters)
        refreshFitParameters();
}

void Window::refreshDepthProfile(const std::vector<ibeamcore::Layer> &layers) {
    std::vector<SpectrumView::LayerIntervals> intervals;
    QString label;
    if (uncertaintyReport_ && uncertaintyReport_->sampleLayers==layers) {
        const auto &report=*uncertaintyReport_;
        intervals.resize(layers.size());
        bool available=false;
        for (std::size_t i=0;i<layers.size();++i) {
            for (const auto &species:layers[i].species) {
                const auto name=QString("Layer %1.%2").arg(i+1).arg(qtext(species.element));
                const auto index=report.names.indexOf(name);
                if (index<0 || !std::isfinite(report.lower[index]) || !std::isfinite(report.upper[index]) ||
                    report.lower[index]>report.upper[index])
                    continue;
                const auto low=std::clamp(report.lower[index],0.,1.);
                const auto high=std::clamp(report.upper[index],0.,1.);
                if (high>low) {
                    intervals[i].emplace(species.element,std::pair{low,high});
                    available=true;
                }
            }
        }
        if (available)
            label=QString("Shaded bands show %1% confidence intervals for atomic fractions.")
                .arg(100*report.confidence,0,'g',4);
    }
    depthProfile_->setToolTip(label);
    depthProfile_->setDepthProfile(layers,std::move(intervals));
}

void Window::editLayer(int mode) {
    if (running_)
        return;
    auto layers=readLayers(project_.section({"sample"}));
    int row=layerList_->currentRow();
    const int size=static_cast<int>(layers.size());
    if (mode!=1 && (row<0 || row>=size))
        return;
    if (mode==1 || mode==0) {
        LayerDialog dialog(mode==1 ? ibeamcore::Layer{1000.,0.,0.,0.,{{"Si",1.,{}}}} : layers[row],this);
        if (dialog.exec()!=QDialog::Accepted)
            return;
        if (mode==1) {
            layers.insert(layers.begin()+row+1,std::move(dialog.layer));
            ++row;
            remapFitLayers(row,1);
        } else {
            layers[row]=std::move(dialog.layer);
            clearLayerFitValues(row);
        }
    } else if (mode==-1) {
        if (size==1) {
            error("A sample needs at least one layer.");
            return;
        }
        layers.erase(layers.begin()+row);
        remapFitLayers(row,-1);
    } else {
        const int next=row+(mode<0 ? -1 : 1);
        if (next<0 || next>=size)
            return;
        std::swap(layers[row],layers[next]);
        remapFitLayers(std::min(row,next),0);
        row=next;
    }
    toml::array rows;
    for (const auto &layer:layers)
        rows.push_back(encodeLayer(layer));
    project_.section({"sample"}).insert_or_assign("layers",std::move(rows));
    refreshLayers(row);
    changed();
}

void Window::refreshGeometricalStraggling() {
    if (!geometricalStraggling_)
        return;
    const auto &settings=std::as_const(project_).section({"setup","geometry","acceptance"});
    const bool finite=settings["aperture_width_mm"].value_or(0.)>0. &&
        (settings["aperture_shape"].value_or("")!=std::string_view("rectangular") ||
         settings["aperture_height_mm"].value_or(0.)>0.);
    const QSignalBlocker block(geometricalStraggling_);
    geometricalStraggling_->setEnabled(finite);
    geometricalStraggling_->setChecked(finite &&
        std::as_const(project_).section({"calculation","straggling"})["geometrical"].value_or(true));
}

void Window::editDetectorGeometry() {
    if (running_)
        return;
    const auto &settings=std::as_const(project_).section({"setup","geometry","acceptance"});
    QDialog dialog(this);
    dialog.setWindowTitle("Detector Geometry");
    auto *layout=new QVBoxLayout(&dialog);
    auto *note=new QLabel(QStringLiteral("Set the beam spot and detector aperture dimensions for geometrical straggling. "
                                        "The exposure uses the solid angle entered in Setup."));
    note->setWordWrap(true);
    layout->addWidget(note);
    const auto group=[&](const QString &title) {
        auto *box=new QGroupBox(title,&dialog);
        layout->addWidget(box);
        return new QFormLayout(box);
    };
    const auto dimensions=[&](QFormLayout *form,const char *shapeKey,const char *widthKey,const char *heightKey) {
        auto *shape=new QComboBox;
        shape->addItem("Circular",QStringLiteral("circular"));
        shape->addItem("Rectangular",QStringLiteral("rectangular"));
        shape->setCurrentIndex(settings[shapeKey].value_or("")==std::string_view("rectangular") ? 1 : 0);
        auto *width=spin(0.,100000.,settings[widthKey].value_or(0.),4);
        auto *height=spin(0.,100000.,settings[heightKey].value_or(0.),4);
        width->setObjectName(QString::fromLatin1(widthKey));
        form->addRow("Shape",shape);
        form->addRow("Width (mm)",width);
        form->addRow("Height (mm)",height);
        const auto update=[=] {
            const bool rectangular=shape->currentIndex()==1;
            height->setEnabled(rectangular);
            form->labelForField(height)->setEnabled(rectangular);
            qobject_cast<QLabel *>(form->labelForField(width))->setText(rectangular ? "Width (mm)" : "Diameter (mm)");
        };
        connect(shape,&QComboBox::currentIndexChanged,&dialog,update);
        update();
        return std::tuple(shape,width,height);
    };
    const auto [beamShape,beamWidth,beamHeight]=dimensions(group("Incident beam"),
        "beam_shape","beam_width_mm","beam_height_mm");
    auto *positionForm=group("Detector position");
    auto *position=new QComboBox;
    position->addItem("IBM (coplanar)",QStringLiteral("ibm"));
    position->addItem("Cornell",QStringLiteral("cornell"));
    position->addItem("General",QStringLiteral("general"));
    position->setCurrentIndex(std::max(0,position->findData(qtext(settings["position"].value_or(std::string("ibm"))))));
    positionForm->addRow("Geometry",position);
    const auto [apertureShape,apertureWidth,apertureHeight]=dimensions(group("Detector aperture"),
        "aperture_shape","aperture_width_mm","aperture_height_mm");
    auto *distance=spin(.0001,100000.,settings["distance_mm"].value_or(30.),4);
    group("Distance")->addRow("Sample to aperture (mm)",distance);
    auto *actions=new QDialogButtonBox(QDialogButtonBox::Ok|QDialogButtonBox::Cancel);
    layout->addWidget(actions);
    connect(actions,&QDialogButtonBox::accepted,&dialog,&QDialog::accept);
    connect(actions,&QDialogButtonBox::rejected,&dialog,&QDialog::reject);
    if (dialog.exec()!=QDialog::Accepted)
        return;
    auto &data=project_.section({"setup","geometry","acceptance"});
    data.insert_or_assign("beam_shape",beamShape->currentData().toString().toStdString());
    data.insert_or_assign("aperture_shape",apertureShape->currentData().toString().toStdString());
    data.insert_or_assign("position",position->currentData().toString().toStdString());
    data.insert_or_assign("beam_width_mm",beamWidth->value());
    data.insert_or_assign("beam_height_mm",beamHeight->value());
    data.insert_or_assign("aperture_width_mm",apertureWidth->value());
    data.insert_or_assign("aperture_height_mm",apertureHeight->value());
    data.insert_or_assign("distance_mm",distance->value());
    refreshGeometricalStraggling();
    changed();
}

void Window::editFoil() {
    auto &sample=project_.section({"sample"});
    const auto existing=sample.contains("foil") ? readLayers(project_.section({"sample","foil"}))
                                               : std::vector<ibeamcore::Layer>{};
    auto layers=existing;
    const auto incidence=project_.section({"sample"})["foil"]["incidence_angle_deg"].value_or(0.);
    QDialog dialog(this);
    dialog.setWindowTitle("Detector foil");
    auto *form=new QFormLayout(&dialog);
    auto *angle=spin(0.,89.999,incidence);
    auto *list=new QListWidget;
    auto refill=[&] {
        list->clear();
        for (const auto &layer:layers) {
            QStringList elements;
            for (const auto &species:layer.species)
                elements << qtext(species.element);
            list->addItem(number(layer.thickness)+"  ·  "+elements.join(", "));
        }
    };
    refill();
    form->addRow("Incidence (°)",angle);
    form->addRow(list);
    auto *tools=new QHBoxLayout;
    auto *add=button(tools,"Add layer"), *edit=button(tools,"Edit"), *remove=button(tools,"Remove");
    form->addRow(tools);
    connect(add,&QPushButton::clicked,&dialog,[&] {
        LayerDialog layer({100.,0.,0.,0.,{{"C",1.,{}}}},&dialog);
        if (layer.exec()==QDialog::Accepted) {
            layers.push_back(std::move(layer.layer));
            refill();
        }
    });
    connect(edit,&QPushButton::clicked,&dialog,[&] {
        const auto row=list->currentRow();
        if (row<0)
            return;
        LayerDialog layer(layers[row],&dialog);
        if (layer.exec()==QDialog::Accepted) {
            layers[row]=std::move(layer.layer);
            refill();
        }
    });
    connect(remove,&QPushButton::clicked,&dialog,[&] {
        if (const auto row=list->currentRow(); row>=0) {
            layers.erase(layers.begin()+row);
            refill();
        }
    });
    auto *actions=new QDialogButtonBox(QDialogButtonBox::Ok|QDialogButtonBox::Cancel);
    form->addRow(actions);
    connect(actions,&QDialogButtonBox::accepted,&dialog,&QDialog::accept);
    connect(actions,&QDialogButtonBox::rejected,&dialog,&QDialog::reject);
    if (dialog.exec()!=QDialog::Accepted)
        return;
    if (layers.empty()) {
        sample.erase("foil");
    } else {
        toml::array rows;
        for (const auto &layer:layers)
            rows.push_back(encodeLayer(layer));
        sample.insert_or_assign("foil",toml::table{{"incidence_angle_deg",angle->value()},{"layers",std::move(rows)}});
    }
    refreshLayers();
    changed();
}

QWidget *Window::buildPlot() {
    auto *panel = new QGroupBox("Spectra");
    auto *layout = new QVBoxLayout(panel);
    plot_ = new SpectrumView;
    layout->addWidget(plot_,1);
    auto *toolbar = new QWidget;
    auto *options = new QHBoxLayout(toolbar);
    options->setContentsMargins(0,0,0,0);
    auto *axis = new QComboBox;
    axis->addItems({"Channel","Energy (keV)"});
    options->addWidget(axis);
    auto *exportButton = button(options,"Export CSV…");
    elements_ = new QCheckBox("Elemental spectra");
    elements_->setToolTip("Show pre-pileup element contributions. The Simulated curve includes the configured pileup.");
    options->addWidget(elements_);
    elementEdges_=new QCheckBox("Elemental Edge");
    elementEdges_->setToolTip("Nominal surface energies. Right-click the plot to show isotope edge labels.");
    options->addWidget(elementEdges_);
    connect(elementEdges_,&QCheckBox::toggled,this,[this]{refreshSurfaceEdges();});
    auto *elementChoices = button(options,"Elements");
    elementMenu_ = new QMenu(elementChoices);
    elementChoices->setMenu(elementMenu_);
    connect(elementMenu_,&QMenu::aboutToShow,this,[this] {
        std::map<QString,bool> previous;
        for (auto *action:elementMenu_->actions())
            previous[action->text()]=action->isChecked();
        elementMenu_->clear();
        for (const auto &[name,counts]:curves_) {
            if (!name.ends_with("-Contribution"))
                continue;
            const auto symbol=qtext(name).section('-',0,0);
            auto *action=elementMenu_->addAction(symbol);
            action->setCheckable(true);
            action->setChecked(!previous.contains(symbol) || previous.at(symbol));
            connect(action,&QAction::toggled,this,[this,name](bool show) {
                elements_->setChecked(true);
                plot_->setElementVisible(name,show);
            });
        }
        if (elementMenu_->isEmpty())
            elementMenu_->addAction("No contributions available")->setEnabled(false);
    });
    auto *smooth = new QComboBox;
    smooth->addItems({"Smoothing off","3-channel mean","5-channel mean","9-channel mean"});
    options->addWidget(smooth);
    options->addStretch();
    auto *scroll = new QScrollArea;
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setWidgetResizable(true);
    scroll->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    scroll->setWidget(toolbar);
    auto fitToolbar = [scroll,toolbar](int minimum,int maximum) {
        const auto barHeight = maximum>minimum ? scroll->horizontalScrollBar()->sizeHint().height() : 0;
        const auto height = toolbar->sizeHint().height()+barHeight;
        if (scroll->height()!=height)
            scroll->setFixedHeight(height);
    };
    connect(scroll->horizontalScrollBar(),&QScrollBar::rangeChanged,this,fitToolbar);
    fitToolbar(0,0);
    layout->addWidget(scroll);
    auto *status=statusBar();
    if (!plotStatus_) {
        status->setObjectName("plotStatusBar");
        status->setSizeGripEnabled(false);
        plotStatus_=new QLabel;
        status->addWidget(plotStatus_,1);
        plotWarnings_=new QPushButton;
        plotWarnings_->setObjectName("statusWarnings");
        plotWarnings_->setToolTip("Show cross-section warnings from the latest simulation");
        status->addPermanentWidget(plotWarnings_);
        connect(plotWarnings_,&QPushButton::clicked,this,[this] {
            QDialog dialog(this);
            dialog.setWindowTitle("Cross-section warnings");
            auto *content=new QVBoxLayout(&dialog);
            auto *details=new QPlainTextEdit(simulationWarnings_.join("\n\n"));
            details->setReadOnly(true);
            content->addWidget(details);
            auto *buttons=new QDialogButtonBox(QDialogButtonBox::Close);
            content->addWidget(buttons);
            connect(buttons,&QDialogButtonBox::rejected,&dialog,&QDialog::reject);
            dialog.resize(640,320);
            dialog.exec();
        });
    }
    status->clearMessage();
    plotStatus_->setText(running_ ? "Calculating…" : "Ready");
    plotStatus_->setToolTip({});
    simulationWarnings_.clear();
    plotWarnings_->hide();
    connect(exportButton,&QPushButton::clicked,this,[this]{exportCsv();});
    connect(axis,&QComboBox::currentIndexChanged,plot_,[plot=plot_](int index){plot->setEnergyAxis(index==1);});
    connect(elements_,&QCheckBox::toggled,this,[this](bool show) {
        plot_->setElements(show);
        setFitElementalCapture(show);
        if (!running_ && show && std::none_of(curves_.begin(),curves_.end(),[](const auto &entry){
                return entry.first.ends_with("-Contribution");
            }))
            plotStatus_->setText("Press F6 to calculate elemental contributions");
    });
    connect(smooth,&QComboBox::currentIndexChanged,this,[this](int index) {
        constexpr std::array radii{0,1,2,4};
        plot_->setSmoothing(radii[index]);
    });
    return panel;
}

QWidget *Window::buildCatalog() {
    auto *panel = new QGroupBox("Cross sections");
    panel->setProperty("settingsTone","cross-sections");
    auto *summary = new QVBoxLayout(panel);
    crossSectionSummary_ = new CrossSectionTree;
    crossSectionSummary_->setHeaderLabels({"Channel / file","Range (keV)","Year","Status"});
    crossSectionSummary_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    crossSectionSummary_->setMinimumHeight(155);
    crossSectionSummary_->header()->setSectionResizeMode(0,QHeaderView::Stretch);
    crossSectionSummary_->header()->setSectionResizeMode(1,QHeaderView::ResizeToContents);
    setYearColumn(crossSectionSummary_,2);
    crossSectionSummary_->header()->setSectionResizeMode(3,QHeaderView::Interactive);
    crossSectionSummary_->header()->resizeSection(3,crossSectionSummary_->fontMetrics().horizontalAdvance("Fallback")+24);
    summary->addWidget(crossSectionSummary_);
    auto *manage = new QPushButton("Manage cross sections…");
    manage->setObjectName("manageCrossSections");
    summary->addWidget(manage);
    catalogDialog_ = new QDialog(panel);
    catalogDialog_->setWindowTitle("Manage cross sections");
    catalogDialog_->setSizeGripEnabled(true);
    catalogDialog_->resize(1080,620);
    auto *layout = new QVBoxLayout(catalogDialog_);
    auto &cross = project_.section({"calculation","cross_section"});
    auto *screen = new QComboBox;
    screen->setObjectName("rutherfordScreening");
    screen->addItems({"none","lecuyer","andersen","universal"});
    screen->setCurrentText(qtext(cross["rutherford_screening"].value_or(std::string("none"))));
    auto *elastic = new QCheckBox("Include elastic");
    elastic->setChecked(cross["include_elastic"].value_or(true));
    auto *elasticControls = new QHBoxLayout;
    auto *screenLabel = new QLabel("Rutherford screening");
    screenLabel->setBuddy(screen);
    elasticControls->addWidget(elastic);
    elasticControls->addSpacing(12);
    elasticControls->addWidget(screenLabel);
    elasticControls->addWidget(screen);
    const auto updateScreening=[screenLabel,screen](bool enabled) {
        screen->setEnabled(enabled);
        screenLabel->setEnabled(enabled);
    };
    connect(elastic,&QCheckBox::toggled,screen,updateScreening);
    updateScreening(elastic->isChecked());
    connect(screen,&QComboBox::currentTextChanged,this,[this](const QString &text) {
        catalogProject().section({"calculation","cross_section"}).insert_or_assign("rutherford_screening",text.toStdString());
        crossSectionsChanged();
    });
    connect(elastic,&QCheckBox::toggled,this,[this](bool value) {
        catalogProject().section({"calculation","cross_section"}).insert_or_assign("include_elastic",value);
        crossSectionsChanged();
    });
    auto *tools = new QHBoxLayout;
    layout->addLayout(tools);
    auto *choose = button(tools,"R33 folder…"), *rescan = button(tools,"Scan");
    connect(choose,&QPushButton::clicked,this,[this]{scan(true);});
    connect(rescan,&QPushButton::clicked,this,[this]{scan(false);});
    auto *sigmaCalc=button(tools,QStringLiteral("Fetch SigmaCalc\u2026"));
    sigmaCalc->setToolTip("Download evaluated cross sections for the current beam and detector angle.");
    connect(sigmaCalc,&QPushButton::clicked,this,[this]{downloadSigmaCalc();});
    folder_=new QLabel(qtext(cross["r33_folder"].value_or(std::string("No folder selected"))));
    folder_->setWordWrap(true);
    layout->addWidget(folder_);
    auto *filters=new QHBoxLayout;
    layout->addLayout(filters);
    angle_=spin(0.,180.,project_.section({"setup","geometry"})["scattering_angle_deg"].value_or(180.),4);
    tolerance_=spin(0.,180.,1.,4);
    search_=new QLineEdit;
    search_->setPlaceholderText("Element, reaction, or filename");
    filters->addWidget(new QLabel("Filter angle (°)"));
    filters->addWidget(angle_);
    filters->addWidget(new QLabel("Tolerance (°)"));
    filters->addWidget(tolerance_);
    filters->addSpacing(10);
    filters->addLayout(elasticControls);
    filters->addSpacing(10);
    filters->addWidget(search_,1);
    auto *split=new GripSplitter(Qt::Horizontal);
    split->setChildrenCollapsible(false);
    layout->addWidget(split,1);
    auto *browser=new QGroupBox("Available tables");
    auto *browserLayout=new QVBoxLayout(browser);
    auto *selection=new QGroupBox("Selected cross sections");
    auto *selectionLayout=new QVBoxLayout(selection);
    split->addWidget(browser);
    split->addWidget(selection);
    split->setSizes({530,530});
    split->rememberSizes("crossSections");
    available_=new CrossSectionTree;
    available_->setHeaderLabels({"File / channel","Angle / Q (keV)","Energy range (keV)","Year"});
    available_->header()->setSectionResizeMode(0,QHeaderView::Stretch);
    available_->header()->setSectionResizeMode(1,QHeaderView::ResizeToContents);
    available_->header()->setSectionResizeMode(2,QHeaderView::ResizeToContents);
    setYearColumn(available_,3);
    browserLayout->addWidget(available_,1);
    selected_=new CrossSectionTree;
    selected_->setHeaderLabels({"Channel / file","Range (keV)","Year","Status"});
    selected_->header()->setSectionResizeMode(0,QHeaderView::Stretch);
    selected_->header()->setSectionResizeMode(1,QHeaderView::ResizeToContents);
    setYearColumn(selected_,2);
    selected_->header()->setSectionResizeMode(3,QHeaderView::Interactive);
    selected_->header()->resizeSection(3,selected_->fontMetrics().horizontalAdvance("Estimated 99% composition")+24);
    selectionLayout->addWidget(selected_,1);
    auto *automatic=new QPushButton("Auto-select");
    auto *automaticRow=new QHBoxLayout;
    browserLayout->addLayout(automaticRow);
    automaticRow->addWidget(automatic);
    automatic->setToolTip("Use the angle filter. Prefer SigmaCalc tables, then the newest source.");
    autoIsotropy_=new QCheckBox("Include isotropic estimates in Auto-select");
    automaticRow->addWidget(autoIsotropy_);
    automaticRow->addStretch();
    autoIsotropy_->setToolTip("Use angle-integrated two-body data only where measured differential data leave a gap.");
    auto *actions=new QHBoxLayout;
    selectionLayout->addLayout(actions);
    auto *edit=button(actions,"Edit range…");
    auto *remove=button(actions,"Remove range");
    auto *reset=button(actions,"Reset all");
    selectedR33Count_=new QLabel("0 R33 files selected");
    selectedR33Count_->setToolTip("Distinct R33 files in the selected ranges for the current sample.");
    actions->addWidget(selectedR33Count_);
    actions->addStretch();
    connect(automatic,&QPushButton::clicked,this,[this]{autoSelectCrossSections();});
    connect(edit,&QPushButton::clicked,this,[this]{updateRange(false);});
    connect(remove,&QPushButton::clicked,this,[this]{updateRange(true);});
    connect(reset,&QPushButton::clicked,this,[this] {
        if (QMessageBox::question(catalogDialog_,"Reset cross sections?",
            "Clear all selected R33 ranges? Elastic scattering will use default_rbs when enabled.",
            QMessageBox::Yes|QMessageBox::No,QMessageBox::No)!=QMessageBox::Yes)
            return;
        catalogProject().section({"calculation","cross_section"}).erase("elements");
        crossSectionsChanged();
    });
    connect(available_,&QTreeWidget::itemChanged,this,[this](QTreeWidgetItem *item,int column) {
        if (column!=0 || !item->data(0,Qt::UserRole).isValid())
            return;
        const auto index=item->data(0,Qt::UserRole).toULongLong();
        const bool checked=item->checkState(0)==Qt::Checked;
        QTimer::singleShot(0,catalogDialog_,[this,index,checked] {
            if (catalogDraft_)
                toggleCrossSection(index,checked);
        });
    });
    connect(available_,&QTreeWidget::itemClicked,this,[this](QTreeWidgetItem *item) {
        const auto index=item->data(0,Qt::UserRole);
        if (index.isValid() && item->checkState(0)==Qt::Checked)
            revealSelectedCrossSection(index.toULongLong());
    });
    connect(selected_,&QTreeWidget::itemDoubleClicked,this,[this]{updateRange(false);});
    connect(search_,&QLineEdit::textChanged,this,[this]{refreshCatalog();});
    connect(angle_,&QDoubleSpinBox::valueChanged,this,[this]{refreshCatalog();});
    connect(tolerance_,&QDoubleSpinBox::valueChanged,this,[this]{refreshCatalog();});
    catalogStatus_=new QLabel(catalog_.entries.empty() ? "Choose or scan an R33 folder" :
        QString("%1 supported tables · %2 skipped").arg(catalog_.entries.size()).arg(catalog_.diagnostics.size()));
    catalogStatus_->setWordWrap(true);
    auto *footer=new QHBoxLayout;
    layout->addLayout(footer);
    footer->addWidget(catalogStatus_,1);
    diagnostics_=new QPushButton("Scan diagnostics…");
    diagnostics_->setEnabled(!catalog_.diagnostics.empty());
    footer->addWidget(diagnostics_);
    auto *check=button(footer,"Check selections…");
    connect(check,&QPushButton::clicked,this,[this,check] {
        check->setEnabled(false);
        auto *watcher=new QFutureWatcher<QStringList>(catalogDialog_);
        connect(watcher,&QFutureWatcher<QStringList>::finished,catalogDialog_,[this,watcher,check] {
            auto lines=watcher->future().takeResult();
            watcher->deleteLater();
            check->setEnabled(true);
            if (!catalogDialog_->isVisible())
                return;
            const auto icon=lines.empty() ? QMessageBox::Information :
                lines.front().startsWith("Error") ? QMessageBox::Critical :
                lines.front().startsWith("Warning") ? QMessageBox::Warning : QMessageBox::Information;
            QMessageBox box(icon,"Cross-section preflight",
                lines.empty() ? "No cross-section issues found." : "Cross-section diagnostics",
                QMessageBox::Ok,catalogDialog_);
            if (!lines.empty()) {
                box.setText(lines.mid(0,4).join("\n\n"));
                if (lines.size()>4)
                    box.setDetailedText(lines.join('\n'));
            }
            box.exec();
        });
        auto snapshot=project_;
        snapshot.section({"calculation","cross_section"})=catalogProject().section({"calculation","cross_section"});
        watcher->setFuture(QtConcurrent::run([snapshot=std::move(snapshot)] {
            QStringList lines;
            try {
                const auto experiment=snapshot.experiment();
                ibeamsim::IBeamEngine engine(snapshot.calculation(experiment));
                for (const auto &diagnostic:engine.preflight(experiment)) {
                    using Severity=ibeamsim::DiagnosticSeverity;
                    const QString label=diagnostic.severity==Severity::error ? "Error" :
                        diagnostic.severity==Severity::warning ? "Warning" : "Information";
                    lines << label+" · "+qtext(diagnostic.message);
                }
            } catch (const std::exception &exception) {
                lines << "Error · "+QString::fromUtf8(exception.what());
            }
            return lines;
        }));
    });
    auto *saveSelections=button(footer,"Save");
    saveSelections->setObjectName("saveCrossSectionSettings");
    saveSelections->setToolTip("Apply the cross-section settings to the open project");
    connect(saveSelections,&QPushButton::clicked,catalogDialog_,&QDialog::accept);
    for (auto *action : catalogDialog_->findChildren<QPushButton *>()) {
        action->setAutoDefault(false);
        action->setDefault(false);
    }
    connect(manage,&QPushButton::clicked,catalogDialog_,[this,screen,elastic,updateScreening] {
        auto &committed=project_.section({"calculation","cross_section"});
        catalogDraft_.emplace();
        auto &draft=catalogDraft_->section({"calculation","cross_section"});
        draft=committed;
        {
            const QSignalBlocker blockScreen(screen), blockElastic(elastic);
            screen->setCurrentText(qtext(draft["rutherford_screening"].value_or(std::string("none"))));
            elastic->setChecked(draft["include_elastic"].value_or(true));
        }
        updateScreening(elastic->isChecked());
        refreshCatalog();
        const bool accepted=catalogDialog_->exec()==QDialog::Accepted;
        const bool modified=accepted && draft!=committed;
        if (modified)
            committed=std::move(draft);
        catalogDraft_.reset();
        if (!accepted && catalogBeforeFolderChange_) {
            catalog_=std::move(*catalogBeforeFolderChange_);
            catalogStatus_->setText(QString("%1 supported tables · %2 skipped")
                .arg(catalog_.entries.size()).arg(catalog_.diagnostics.size()));
            diagnostics_->setEnabled(!catalog_.diagnostics.empty());
        }
        catalogBeforeFolderChange_.reset();
        folder_->setText(qtext(committed["r33_folder"].value_or(std::string("No folder selected"))));
        if (modified)
            changed("Cross-section settings applied");
        else
            refreshCatalog();
    });
    connect(diagnostics_,&QPushButton::clicked,this,[this] {
        const auto log=catalog_.diagnostics.join('\n');
        QDialog dialog(catalogDialog_);
        dialog.setWindowTitle("R33 scan details");
        dialog.setMinimumSize(520,360);
        dialog.setSizeGripEnabled(true);
        auto *layout=new QVBoxLayout(&dialog);
        layout->addWidget(new QLabel(QString("%1 files skipped").arg(catalog_.diagnostics.size())));
        auto *details=new QPlainTextEdit(log);
        details->setReadOnly(true);
        layout->addWidget(details,1);
        auto *buttons=new QDialogButtonBox(QDialogButtonBox::Close);
        auto *copy=buttons->addButton("Copy all",QDialogButtonBox::ActionRole);
        layout->addWidget(buttons);
        connect(copy,&QPushButton::clicked,&dialog,[log] {
            QApplication::clipboard()->setText(log);
        });
        connect(buttons,&QDialogButtonBox::rejected,&dialog,&QDialog::reject);
        dialog.resize(780,520);
        dialog.exec();
    });
    return panel;
}

Project &Window::catalogProject() {
    return catalogDraft_ ? *catalogDraft_ : project_;
}

void Window::crossSectionsChanged() {
    if (catalogDraft_)
        refreshCatalog();
    else
        changed();
}

void Window::prepareProjectCatalog() {
    const auto folder=qtext(std::as_const(project_).section({"calculation","cross_section"})
                            ["r33_folder"].value_or(std::string{}));
    if (folder.isEmpty() || !QDir(folder).exists())
        return;
    QEventLoop loading;
    bool ready=false;
    connect(&catalogJob_,&QFutureWatcher<Catalog>::finished,&loading,[&] {
        ready=true;
        loading.quit();
    });
    if (scan(false,false) && !ready)
        loading.exec(QEventLoop::ExcludeUserInputEvents);
}

bool Window::scan(bool choose,bool showProgress) {
    if (catalogJob_.isRunning())
        return false;
    auto &cross=catalogProject().section({"calculation","cross_section"});
    auto folder=qtext(cross["r33_folder"].value_or(std::string{}));
    if (choose) {
        folder=QFileDialog::getExistingDirectory(catalogDialog_,"Select R33 database",folder);
        if (folder.isEmpty())
            return false;
        const auto old=qtext(cross["r33_folder"].value_or(std::string{}));
        if (folder!=old && cross.contains("elements") &&
            QMessageBox::question(catalogDialog_,"Change R33 database",
                "Existing selections will be resolved against the new folder. Continue?")!=QMessageBox::Yes)
            return false;
        if (folder!=old) {
            if (catalogDraft_ && !catalogBeforeFolderChange_)
                catalogBeforeFolderChange_.emplace(std::move(catalog_));
            catalog_={};
            cross.insert_or_assign("r33_folder",folder.toStdString());
            folder_->setText(folder);
            crossSectionsChanged();
        }
    }
    if (folder.isEmpty() || !QDir(folder).exists()) {
        error("Choose an existing R33 database folder.");
        return false;
    }
    stopScan_=std::make_shared<std::atomic_bool>(false);
    catalogScanFolder_=folder;
    catalog_={};
    refreshCatalog();
    catalogStatus_->setText("Reading R33 files…");
    if (showProgress) {
        QWidget *parent=catalogDialog_->isVisible() ? static_cast<QWidget *>(catalogDialog_) : this;
        scanProgress_=new QProgressDialog("Indexing the R33 database…","Cancel",0,0,parent);
        scanProgress_->setWindowTitle("Scan cross-section database");
        scanProgress_->setWindowModality(Qt::WindowModal);
        scanProgress_->setMinimumDuration(0);
        scanProgress_->setAutoClose(false);
        scanProgress_->setAutoReset(false);
        connect(scanProgress_,&QProgressDialog::canceled,this,[this] { if (stopScan_) *stopScan_=true; });
        scanProgress_->show();
    }
    catalogJob_.setFuture(QtConcurrent::run(scanCatalog,localPath(folder),stopScan_));
    return true;
}
namespace {
using Range = std::pair<double,double>;

QString rangeLabel(double lower,double upper) {
    return number(lower)+" – "+number(upper);
}

std::string targetName(const std::string &reaction) {
    return reaction.substr(0,reaction.find('('));
}

std::string elasticName(const std::string &target,const std::string &projectile) {
    return ibeamsim::canonical_r33_reaction(target+"("+projectile+","+projectile+")"+target);
}

std::optional<std::string> collectionFor(const fs::path &root,const fs::path &path) {
    const auto relative=path.lexically_relative(root);
    const auto first=relative.begin();
    if (first==relative.end() || *first==".." || std::next(first)==relative.end())
        return {};
    return utf8Path(*first);
}

bool sameFile(const auto &data,const fs::path &root,const CatalogEntry &candidate) {
    const auto name=qtext(data["file"].value_or(std::string{}));
    const auto collection=data["collection"].template value<std::string>();
    return displayPath(candidate.path.filename()).compare(name,Qt::CaseInsensitive)==0 &&
        (!collection || collectionFor(root,candidate.path)==collection);
}

toml::table makeRange(const CatalogEntry &entry,const fs::path &root,double lower,double upper) {
    toml::table result{{"file",utf8Path(entry.path.filename())},
        {"energy_min_kev",lower},{"energy_max_kev",upper},{"use_detector_angle",true}};
    if (auto collection=collectionFor(root,entry.path))
        result.insert("collection",*collection);
    if (entry.metadata.kind==ibeamsim::R33DataKind::total)
        result.insert("assume_isotropic_cm",true);
    return result;
}

const toml::table *channelsFor(const Project &project,std::string_view element,std::string_view target) {
    const auto &cross=project.section({"calculation","cross_section"});
    return cross["elements"][element]["isotopes"][target]["channels"].as_table();
}

std::vector<Range> coveredRanges(const toml::table *channels,const std::string &reaction,
                                 const Catalog &catalog,const fs::path &root,
                                 std::string_view ignoreChannel={},std::size_t ignore=std::size_t(-1)) {
    std::vector<Range> result;
    if (!channels)
        return result;
    for (const auto &[name,schedule]:*channels) {
        const auto *ranges=schedule.as_array();
        if (!ranges || ibeamsim::canonical_r33_reaction(name.str())!=reaction)
            continue;
        for (std::size_t i=0;i<ranges->size();++i) {
            if (i==ignore && name.str()==ignoreChannel)
                continue;
            const auto entry=toml::node_view{(*ranges)[i]};
            if (entry["file"].value_or(std::string{})=="default_rbs")
                continue;
            const auto source=std::find_if(catalog.entries.begin(),catalog.entries.end(),[&](const auto &candidate) {
                return sameFile(entry,root,candidate);
            });
            result.emplace_back(entry["energy_min_kev"].value_or(
                                    source==catalog.entries.end() ? 0. : source->metadata.minimumKeV),
                                entry["energy_max_kev"].value_or(
                                    source==catalog.entries.end() ? std::numeric_limits<double>::infinity()
                                                                  : source->metadata.maximumKeV));
        }
    }
    std::sort(result.begin(),result.end());
    return result;
}

std::vector<Range> uncovered(double lower,double upper,std::vector<Range> occupied) {
    // Display and select inclusive limits with one keV between adjacent ranges.
    constexpr double separationKeV=1.;
    std::vector<Range> result;
    for (const auto &[a,b]:occupied) {
        if (lower>=upper)
            break;
        const auto end=std::min(a-separationKeV,upper);
        if (end>lower)
            result.emplace_back(lower,end);
        lower=std::max(lower,b+separationKeV);
    }
    if (lower<upper)
        result.emplace_back(lower,upper);
    return result;
}
}

void Window::refreshCatalog() {
    if (!available_)
        return;
    const QSignalBlocker block(available_);
    available_->clear();
    selected_->clear();
    if (!catalogDraft_)
        crossSectionSummary_->clear();
    windows_.clear();
    try {
        std::set<std::pair<QString,QString>> selectedR33Files;
        const auto targets=activeTargets(project_);
        std::vector<decltype(targets)::const_iterator> targetOrder;
        for (auto it=targets.begin();it!=targets.end();++it)
            targetOrder.push_back(it);
        std::sort(targetOrder.begin(),targetOrder.end(),[](auto lhs,auto rhs) {
            const auto key=[](ibeamsim::Ion ion) {
                return std::pair{ion.atomicNumber,ion.massNumber==0 ? std::numeric_limits<int>::max() : ion.massNumber};
            };
            return key(lhs->second.second)<key(rhs->second.second);
        });
        const auto experiment=project_.experiment();
        const auto &measurement=experiment.setup.measurements.front();
        const auto detectorAngle=measurement.detector.geometry.scatteringAngle;
        const auto beam=ibeamsim::ion(measurement.beam.particle);
        const auto &cross=std::as_const(catalogProject()).section({"calculation","cross_section"});
        const auto root=fs::u8path(cross["r33_folder"].value_or(std::string{}));
        const auto includeElastic=cross["include_elastic"].value_or(true);
        const auto cutoff=project_.section({"calculation","transport"})["cutoff_kev"].value_or(10.);
        const auto energy=measurement.beam.energy;
        const auto search=search_->text();
        std::map<QString,QTreeWidgetItem *> groups, chosenGroups;
        auto group=[&](QString key,QTreeWidgetItem *parent,QString label) {
            if (const auto it=groups.find(key);it!=groups.end())
                return it->second;
            auto *item=parent ? new QTreeWidgetItem(parent,{label}) : new QTreeWidgetItem(available_,{label});
            groups.emplace(std::move(key),item);
            return item;
        };
        auto availableChannel=[&](const std::string &symbol,const std::string &target,const std::string &reaction) {
            const auto e=qtext(symbol), t=qtext(target), r=qtext(reaction);
            return group(e+'/'+t+'/'+r,group(e+'/'+t,group(e,nullptr,e),target.starts_with("nat") ? "Natural "+e : t),r);
        };
        auto chosenChannel=[&](const std::string &reaction) {
            const auto name=qtext(reaction);
            const auto [it,inserted]=chosenGroups.try_emplace(name,nullptr);
            if (inserted)
                it->second=new QTreeWidgetItem(selected_,{name});
            return it->second;
        };

        // A natural target table is a mixture measurement. Only isotope-resolved
        // tables enter this catalog; each active isotope has its own elastic fallback.
        for (const auto entry:targetOrder) {
            const auto &[target,identity]=*entry;
            const auto &[element,ion]=identity;
            if (!includeElastic)
                break;
            if (ion.massNumber==0)
                continue;
            const auto reaction=elasticName(target,measurement.beam.particle);
            if (search.isEmpty() || (qtext(reaction)+" default_rbs").contains(search,Qt::CaseInsensitive)) {
                auto *parent=availableChannel(element,target,reaction);
                auto *entry=new QTreeWidgetItem(parent,{"default_rbs",{},"Uncovered energies","—"});
                entry->setTextAlignment(2,Qt::AlignCenter);
                entry->setCheckState(0,Qt::Checked);
                entry->setFlags(entry->flags() & ~Qt::ItemIsUserCheckable);
                entry->setToolTip(0,"Automatic screened Rutherford fallback for this isotope.");
            }
        }

        for (std::size_t i=0;i<catalog_.entries.size();++i) {
            const auto &candidate=catalog_.entries[i];
            const auto &metadata=candidate.metadata;
            const auto target=targetName(metadata.reaction);
            const auto active=targets.find(target);
            if (metadata.channel.projectile!=beam || active==targets.end() ||
                (!includeElastic && metadata.channel.elastic()) ||
                (metadata.kind!=ibeamsim::R33DataKind::total &&
                 std::abs(metadata.labAngleDegrees-angle_->value())>tolerance_->value()))
                continue;
            const auto name=displayPath(candidate.path.filename());
            if (!search.isEmpty() && !(qtext(metadata.reaction)+" "+name).contains(search,Qt::CaseInsensitive))
                continue;
            bool checked=false;
            if (const auto *channels=channelsFor(catalogProject(),active->second.first,target))
                for (const auto &[reaction,schedule]:*channels) {
                    const auto *ranges=schedule.as_array();
                    if (!ranges || ibeamsim::canonical_r33_reaction(reaction.str())!=metadata.reaction)
                        continue;
                    checked |= std::any_of(ranges->begin(),ranges->end(),[&](const auto &entry) {
                        return sameFile(toml::node_view{entry},root,candidate);
                    });
                }
            auto *channel=availableChannel(active->second.first,target,metadata.reaction);
            const auto quantity=metadata.kind==ibeamsim::R33DataKind::total
                ? QString("Total / ")+number(metadata.channel.qKeV)
                : number(metadata.labAngleDegrees)+"° / "+number(metadata.channel.qKeV);
            auto *item=new QTreeWidgetItem(channel,{name,quantity,
                rangeLabel(metadata.minimumKeV,metadata.maximumKeV),
                metadata.publicationYear ? QString::number(metadata.publicationYear) : "—"});
            item->setTextAlignment(2,Qt::AlignCenter);
            item->setTextAlignment(3,Qt::AlignCenter);
            item->setData(0,Qt::UserRole,static_cast<qulonglong>(i));
            item->setCheckState(0,checked ? Qt::Checked : Qt::Unchecked);
            item->setToolTip(0,displayPath(candidate.path));
            item->setData(0,r33PathRole,displayPath(candidate.path));
            if (metadata.kind==ibeamsim::R33DataKind::total)
                item->setToolTip(1,"Angle-integrated two-body cross section. Select to explicitly assume isotropic CM emission.");
            else if (!angleMatches(metadata.labAngleDegrees,detectorAngle))
                item->setToolTip(1,"Selecting this table uses its differential values at the detector angle without angular interpolation.");
        }
        available_->expandAll();

        for (const auto targetEntry:targetOrder) {
            const auto &[target,identity]=*targetEntry;
            const auto &[element,ion]=identity;
            const auto *channels=channelsFor(catalogProject(),element,target);
            const auto elastic=elasticName(target,measurement.beam.particle);
            std::vector<Range> elasticCoverage;
            if (channels)
                for (const auto &[name,schedule]:*channels) {
                    const auto *ranges=schedule.as_array();
                    if (!ranges)
                        continue;
                    const auto reaction=ibeamsim::canonical_r33_reaction(name.str());
                    for (std::size_t index=0;index<ranges->size();++index) {
                        const auto entry=toml::node_view{(*ranges)[index]};
                        const auto file=qtext(entry["file"].value_or(std::string{}));
                        if (file=="default_rbs")
                            continue;
                        if (!file.isEmpty())
                            selectedR33Files.emplace(qtext(entry["collection"].value_or(std::string{})),file);
                        const auto found=std::find_if(catalog_.entries.begin(),catalog_.entries.end(),[&](const auto &candidate) {
                            return sameFile(entry,root,candidate);
                        });
                        QString status="Scan folder";
                        int year=0;
                        auto lower=entry["energy_min_kev"].value<double>();
                        auto upper=entry["energy_max_kev"].value<double>();
                        if (found!=catalog_.entries.end()) {
                            const auto &m=found->metadata;
                            lower=std::max(lower.value_or(m.minimumKeV),m.minimumKeV);
                            upper=std::min(upper.value_or(m.maximumKeV),m.maximumKeV);
                            year=m.publicationYear;
                            if (m.channel.projectile!=beam)
                                status="Projectile mismatch";
                            else if (!includeElastic && m.channel.elastic())
                                status="Elastic off";
                            else if (*upper<=*lower)
                                status="Invalid range";
                            else {
                                if (m.kind==ibeamsim::R33DataKind::total)
                                    status=entry["assume_isotropic_cm"].value_or(false) ? "Isotropic CM" : "Needs isotropy opt-in";
                                else if (m.kind==ibeamsim::R33DataKind::natural_elastic)
                                    status="Natural fallback";
                                else if (m.kind==ibeamsim::R33DataKind::estimated_enriched_elastic)
                                    status="Estimated 99% composition";
                                else
                                    status=angleMatches(m.labAngleDegrees,detectorAngle) ? "Active" :
                                        QString("Using %1° data").arg(number(m.labAngleDegrees));
                                if (m.channel.elastic())
                                    elasticCoverage.emplace_back(*lower,*upper);
                            }
                        } else if (reaction==elastic && lower && upper) {
                            elasticCoverage.emplace_back(*lower,*upper);
                        }
                        auto *item=new QTreeWidgetItem(chosenChannel(reaction),{file,
                            lower && upper ? rangeLabel(*lower,*upper) : "File coverage",
                            year ? QString::number(year) : "—",status});
                        item->setTextAlignment(1,Qt::AlignCenter);
                        item->setTextAlignment(2,Qt::AlignCenter);
                        item->setToolTip(0,file);
                        item->setToolTip(3,status);
                        if (found!=catalog_.entries.end() &&
                            found->metadata.kind==ibeamsim::R33DataKind::estimated_enriched_elastic)
                            item->setToolTip(3,QString("Estimated 99% %1%2; remaining 1% distributed in natural-isotope ratios.")
                                .arg(found->metadata.enrichedMassNumber).arg(qtext(found->metadata.naturalElement)));
                        item->setData(0,Qt::UserRole,static_cast<qulonglong>(windows_.size()));
                        if (found!=catalog_.entries.end()) {
                            item->setData(0,catalogIndexRole,
                                static_cast<qulonglong>(found-catalog_.entries.begin()));
                            item->setData(0,r33PathRole,displayPath(found->path));
                        }
                        windows_.emplace_back(element,target,name.str(),index);
                    }
                }
            if (includeElastic && ion.massNumber!=0) {
                if (const auto *natural=channelsFor(catalogProject(),element,"nat"+element)) {
                    auto ranges=coveredRanges(natural,elasticName("nat"+element,measurement.beam.particle),catalog_,root);
                    elasticCoverage.insert(elasticCoverage.end(),ranges.begin(),ranges.end());
                }
                std::sort(elasticCoverage.begin(),elasticCoverage.end());
                for (const auto &[lower,upper]:uncovered(cutoff,energy,std::move(elasticCoverage))) {
                    auto *item=new QTreeWidgetItem(chosenChannel(elastic),{"default_rbs",rangeLabel(lower,upper),"—","Fallback"});
                    item->setTextAlignment(1,Qt::AlignCenter);
                    item->setTextAlignment(2,Qt::AlignCenter);
                    item->setToolTip(0,"Managed automatically for uncovered elastic energies.");
                }
            }
        }
        selected_->expandAll();
        if (!catalogDraft_) {
            for (int i=0;i<selected_->topLevelItemCount();++i)
                crossSectionSummary_->addTopLevelItem(selected_->topLevelItem(i)->clone());
            crossSectionSummary_->expandAll();
            if (selected_->topLevelItemCount()==0)
                new QTreeWidgetItem(crossSectionSummary_,{"No selected cross sections"});
        }
        selectedR33Count_->setText(selectedR33Files.size()==1 ? "1 R33 file selected" :
            QString("%1 R33 files selected").arg(selectedR33Files.size()));
    } catch (const std::exception &error) {
        selectedR33Count_->clear();
        catalogStatus_->setText(QString::fromUtf8(error.what()));
    }
}

void Window::revealSelectedCrossSection(std::size_t index) {
    for (int i=0;i<selected_->topLevelItemCount();++i) {
        auto *channel=selected_->topLevelItem(i);
        for (int j=0;j<channel->childCount();++j) {
            auto *range=channel->child(j);
            const auto source=range->data(0,catalogIndexRole);
            if (source.isValid() && source.toULongLong()==index) {
                channel->setExpanded(true);
                selected_->setCurrentItem(range);
                selected_->scrollToItem(range,QAbstractItemView::PositionAtCenter);
                return;
            }
        }
    }
}

void Window::toggleCrossSection(std::size_t index,bool checked) {
    if (index>=catalog_.entries.size())
        return;
    const auto &candidate=catalog_.entries[index];
    const auto &metadata=candidate.metadata;
    const auto target=targetName(metadata.reaction);
    const auto targets=activeTargets(project_);
    const auto active=targets.find(target);
    if (active==targets.end())
        return;
    const auto &element=active->second.first;
    auto &cross=catalogProject().section({"calculation","cross_section"});
    const auto root=fs::u8path(cross["r33_folder"].value_or(std::string{}));
    auto &channels=catalogProject().section({"calculation","cross_section","elements",element,"isotopes",target,"channels"});
    if (!checked) {
        for (auto &[name,node]:channels) {
            auto *ranges=node.as_array();
            if (!ranges || ibeamsim::canonical_r33_reaction(name.str())!=metadata.reaction)
                continue;
            for (std::size_t i=ranges->size();i>0;--i)
                if (sameFile(toml::node_view{(*ranges)[i-1]},root,candidate))
                    ranges->erase(ranges->cbegin()+static_cast<std::ptrdiff_t>(i-1));
        }
        crossSectionsChanged();
        return;
    }
    if (metadata.kind==ibeamsim::R33DataKind::total &&
        QMessageBox::question(catalogDialog_,"Assume isotropic emission?",
            "Use this angle-integrated table as an isotropic center-of-mass estimate for the selected reaction?",
            QMessageBox::Yes|QMessageBox::No,QMessageBox::No)!=QMessageBox::Yes) {
        refreshCatalog();
        return;
    }

    auto lo=metadata.minimumKeV, hi=metadata.maximumKeV;
    const auto occupied=coveredRanges(&channels,metadata.reaction,catalog_,root);
    const auto gaps=uncovered(lo,hi,occupied);
    if (gaps.empty()) {
        error("Other cross sections already cover this file's energy range.");
        refreshCatalog();
        return;
    }
    if (gaps.size()!=1 || gaps.front()!=Range{lo,hi}) {
        const auto originalLower=lo, originalUpper=hi;
        std::tie(lo,hi)=gaps.front();
        if (!intervalDialog(catalogDialog_,lo,hi,originalLower,originalUpper)) {
            refreshCatalog();
            return;
        }
    }
    if (std::any_of(occupied.begin(),occupied.end(),[&](const auto &range) {
        return std::max(lo,range.first)<=std::min(hi,range.second);
    })) {
        error("The selected range overlaps another cross section in this channel.");
        refreshCatalog();
        return;
    }
    const auto item=makeRange(candidate,root,lo,hi);
    if (std::count_if(catalog_.entries.begin(),catalog_.entries.end(),[&](const auto &other) {
        return sameFile(toml::node_view{item},root,other);
    })!=1) {
        error("The filename is ambiguous within the database. Choose a narrower R33 folder.");
        refreshCatalog();
        return;
    }
    if (!channels.contains(metadata.reaction))
        channels.insert(metadata.reaction,toml::array{});
    channels[metadata.reaction].as_array()->push_back(item);
    crossSectionsChanged();
    revealSelectedCrossSection(index);
}

void Window::updateRange(bool remove) {
    const auto *item=selected_->currentItem();
    if (!item)
        return;
    if (!item->data(0,Qt::UserRole).isValid()) {
        if (item->text(0)=="default_rbs")
            error("Rutherford fallback is managed automatically while elastic scattering is enabled.");
        return;
    }
    const auto [element,target,name,index]=windows_.at(item->data(0,Qt::UserRole).toULongLong());
    auto &channels=catalogProject().section({"calculation","cross_section","elements",element,"isotopes",target,"channels"});
    auto *schedule=channels[name].as_array();
    if (remove) {
        schedule->erase(schedule->cbegin()+static_cast<std::ptrdiff_t>(index));
    } else {
        auto *entry=(*schedule)[index].as_table();
        const auto root=fs::u8path(catalogProject().section({"calculation","cross_section"})["r33_folder"].value_or(std::string{}));
        const auto source=std::find_if(catalog_.entries.begin(),catalog_.entries.end(),[&](const auto &candidate) {
            return sameFile(toml::node_view{*entry},root,candidate);
        });
        if (source==catalog_.entries.end()) {
            error("Scan the R33 folder before editing file coverage.");
            return;
        }
        const auto minimum=source->metadata.minimumKeV, maximum=source->metadata.maximumKeV;
        double lo=(*entry)["energy_min_kev"].value_or(minimum), hi=(*entry)["energy_max_kev"].value_or(maximum);
        if (!intervalDialog(catalogDialog_,lo,hi,minimum,maximum))
            return;
        const auto occupied=coveredRanges(&channels,source->metadata.reaction,catalog_,root,name,index);
        if (std::any_of(occupied.begin(),occupied.end(),[&](const auto &range) {
            return std::max(lo,range.first)<=std::min(hi,range.second);
        })) {
            error("The selected range overlaps another cross section in this channel.");
            return;
        }
        entry->insert_or_assign("energy_min_kev",lo);
        entry->insert_or_assign("energy_max_kev",hi);
    }
    crossSectionsChanged();
}

void Window::downloadSigmaCalc() {
    if (catalogJob_.isRunning())
        return;
    try {
        const auto experiment=project_.experiment();
        const auto &measurement=experiment.setup.measurements.front();
        if (std::as_const(project_).section({"calculation"})["detected_product"].value_or("")==
            std::string_view("target_recoil"))
            throw std::invalid_argument("SigmaCalc retrieval currently supports detection of the scattered projectile or reaction ejectile.");
        const auto beam=ibeamsim::ion(measurement.beam.particle);
        const auto angle=measurement.detector.geometry.scatteringAngle;
        const QString angleKey=QString::number(angle,'g',15);
        const auto targets=activeTargets(project_);
        auto &cross=catalogProject().section({"calculation","cross_section"});
        const bool includeElastic=cross["include_elastic"].value_or(true);
        // Evaluations listed by the SigmaCalc 2.0 and IBA-EVAL catalogs.
        QString elasticCode;
        QStringList elasticTargets;
        if (beam.atomicNumber==1 && beam.massNumber==1) {
            elasticCode="pp0";
            elasticTargets=QString("4He 10B 12C 13C 14N 16O 19F 20Ne 23Na 24Mg natMg 27Al "
                                   "28Si natSi 31P 32S 40Ar 39K 40Ca 48Ti natTi 52Cr natCr 56Fe natFe").split(' ');
        } else if (beam.atomicNumber==1 && beam.massNumber==2) {
            elasticCode="dd0";
            elasticTargets={"12C","16O"};
        } else if (beam.atomicNumber==2 && beam.massNumber==4) {
            elasticCode="aa0";
            elasticTargets=QString("12C 14N 16O 19F 20Ne 24Mg natMg 28Si natSi natNi natCu natZn "
                                   "natGa natGe natAs natSe natBr natRb natSr natY natZr").split(' ');
        }
        struct Request {
            QString target, apiTarget, code;
        };
        std::vector<Request> requests;
        for (const auto &[name,identity]:targets) {
            const auto target=qtext(name);
            const auto symbol=qtext(identity.first);
            const auto isotope=identity.second.massNumber;
            const auto apiTarget=symbol+"-"+(isotope>0 ? QString::number(isotope) : QString("nat"));
            if (includeElastic && elasticTargets.contains(target))
                requests.push_back({target,apiTarget,elasticCode});
            if (elasticCode=="dd0") {
                if (target=="12C" || target=="14N")
                    requests.push_back({target,apiTarget,"dp0"});
                if (target=="14N")
                    for (const auto *code:{"da0","da1"})
                        requests.push_back({target,apiTarget,QString::fromLatin1(code)});
                if (target=="16O")
                    for (const auto *code:{"dp1","dp2","da0"})
                        requests.push_back({target,apiTarget,QString::fromLatin1(code)});
            }
        }
        if (requests.empty())
            throw std::invalid_argument("No listed SigmaCalc channels match the current beam and sample.");
        auto folder=qtext(cross["r33_folder"].value_or(std::string{}));
        if (folder.isEmpty())
            folder=QDir(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation)).filePath("R33");
        QDir root(folder);
        if (!root.mkpath("SigmaCalcOnline"))
            throw std::runtime_error("Cannot create the SigmaCalc folder in the R33 database.");

        QProgressDialog progress("Retrieving SigmaCalc tables from IAEA","Cancel",0,
                                 static_cast<int>(requests.size()),catalogDialog_);
        progress.setWindowTitle("Fetch SigmaCalc");
        progress.setWindowModality(Qt::WindowModal);
        progress.setMinimumDuration(0);
        progress.setAutoClose(false);
        progress.setAutoReset(false);
        progress.show();
        QNetworkAccessManager network;
        QStringList problems;
        bool browserFallback=false;
        int available=0, completed=0;
        for (const auto &query:requests) {
            if (progress.wasCanceled())
                break;
            progress.setValue(completed++);
            progress.setLabelText(QString("%1 (%2), %3 degrees").arg(query.target,query.code,angleKey));
            const auto url=sigmaCalcRequest(query.apiTarget,query.code,angle);
            const auto file=root.filePath("SigmaCalcOnline/SC_"+query.target+"_"+query.code+"_"+angleKey+".r33");
            const auto validate=[&](const QString &path) {
                const auto data=ibeamsim::inspect_r33(localPath(path));
                const auto reaction=qtext(data.reaction);
                const auto observed=reaction.section('(',1,1).section(')',0,0).remove(',');
                const auto groundState=query.code.endsWith('0') ? query.code.chopped(1) : query.code;
                if (reaction.section('(',0,0)!=query.target ||
                    (observed!=query.code && observed!=groundState) ||
                    !(data.channel.projectile==beam) || std::abs(data.labAngleDegrees-angle)>.001 ||
                    data.kind==ibeamsim::R33DataKind::total ||
                    (data.channel.elastic()!=(query.code==elasticCode)))
                    throw std::runtime_error("The returned reaction, isotope, or angle does not match the request.");
            };
            if (QFileInfo::exists(file)) {
                try {
                    validate(file);
                    ++available;
                    continue;
                } catch (const std::exception &) {
                    // Refresh an invalid or incomplete cache entry from the service.
                }
            }
            QNetworkRequest request(url);
            request.setRawHeader("User-Agent","Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:91.0) Gecko/20100101 Firefox/91.0");
            request.setTransferTimeout(15000);
            auto *reply=network.get(request);
            QEventLoop wait;
            connect(reply,&QNetworkReply::finished,&wait,&QEventLoop::quit);
            connect(&progress,&QProgressDialog::canceled,reply,&QNetworkReply::abort);
            if (!reply->isFinished())
                wait.exec();
            const auto status=reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
            const auto networkError=reply->error();
            const auto errorText=reply->errorString();
            const auto payload=reply->readAll();
            reply->deleteLater();
            if (progress.wasCanceled())
                break;
            if (status==403 || status==429) {
                browserFallback=true;
                problems << QString("IAEA declined the request (HTTP %1). Try again later or download the R33 in a browser and scan it here.").arg(status);
                break;
            }
            try {
                if (networkError!=QNetworkReply::NoError)
                    throw std::runtime_error(errorText.toStdString());
                const auto r33=sigmaCalcR33(payload,url);
                QTemporaryFile staging(root.filePath("SigmaCalcOnline/validate-XXXXXX.r33"));
                if (!staging.open() || staging.write(r33)!=r33.size() || !staging.flush())
                    throw std::runtime_error("Cannot create a temporary R33 file.");
                staging.close();
                validate(staging.fileName());
                QSaveFile output(file);
                if (!output.open(QIODevice::WriteOnly) || output.write(r33)!=r33.size() || !output.commit())
                    throw std::runtime_error("Cannot save the validated SigmaCalc file.");
                ++available;
            } catch (const std::exception &failure) {
                problems << QString("%1 (%2): %3").arg(query.target,query.code,QString::fromUtf8(failure.what()));
            }
        }
        progress.hide();
        if (available>0) {
            if (catalogDraft_ && !cross.contains("r33_folder") && !catalogBeforeFolderChange_)
                catalogBeforeFolderChange_.emplace(std::move(catalog_));
            cross.insert_or_assign("r33_folder",folder.toStdString());
            folder_->setText(folder);
            angle_->setValue(angle);
            scan(false);
        }
        if (available>0 || !problems.empty()) {
            QMessageBox report(available ? QMessageBox::Information : QMessageBox::Warning,"SigmaCalc",
                available ? QString("%1 SigmaCalc tables are ready in the R33 catalog. Select their ranges and click Save to apply them.").arg(available)
                          : QString("No SigmaCalc tables were downloaded."),
                QMessageBox::Ok,catalogDialog_);
            if (!problems.empty()) {
                if (available==0)
                    report.setInformativeText(problems.front());
                report.setDetailedText(problems.join('\n'));
            }
            auto *browser=browserFallback ? report.addButton("Open IBANDL",QMessageBox::ActionRole) : nullptr;
            report.exec();
            if (browser && report.clickedButton()==browser)
                QDesktopServices::openUrl(QUrl("https://www-nds.iaea.org/exfor/ibandl.htm"));
        }
    } catch (const std::exception &failure) {
        error(QString::fromUtf8(failure.what()));
    }
}

void Window::autoSelectCrossSections() {
    try {
        if (catalogJob_.isRunning() || catalog_.entries.empty()) {
            error("Scan the R33 folder before auto-selecting.");
            return;
        }
        const auto targets=activeTargets(project_);
        const auto experiment=project_.experiment();
        const auto &measurement=experiment.setup.measurements.front();
        const auto beam=ibeamsim::ion(measurement.beam.particle);
        auto &cross=catalogProject().section({"calculation","cross_section"});
        const auto root=fs::u8path(cross["r33_folder"].value_or(std::string{}));
        const auto includeElastic=cross["include_elastic"].value_or(true);
        const auto cutoff=project_.section({"calculation","transport"})["cutoff_kev"].value_or(10.);
        const auto energy=measurement.beam.energy;
        const auto angle=angle_->value();
        std::map<std::string,std::vector<const CatalogEntry *>> channels;
        for (const auto &candidate:catalog_.entries) {
            const auto &m=candidate.metadata;
            if (m.channel.projectile==beam && targets.contains(targetName(m.reaction)) &&
                (includeElastic || !m.channel.elastic()) &&
                (m.kind==ibeamsim::R33DataKind::total ? autoIsotropy_->isChecked()
                    : std::abs(m.labAngleDegrees-angle)<=tolerance_->value()) &&
                std::max(cutoff,m.minimumKeV)<std::min(energy,m.maximumKeV))
                channels[m.reaction].push_back(&candidate);
        }
        if (channels.empty()) {
            error("No usable files match the current projectile, sample, and angle filter.");
            return;
        }
        if (cross.contains("elements") && QMessageBox::question(catalogDialog_,"Replace selections?",
            "Replace the current R33 selections for the active isotopes?",
            QMessageBox::Yes|QMessageBox::No,QMessageBox::No)!=QMessageBox::Yes)
            return;
        for (const auto &[target,identity]:targets) {
            auto &definition=catalogProject().section({"calculation","cross_section","elements",identity.first,"isotopes",target});
            definition.erase("channels");
        }
        for (auto &[reaction,candidates]:channels) {
            const auto priority=[&](const CatalogEntry *entry) {
                const auto &m=entry->metadata;
                const auto sigmaCalc=displayPath(entry->path.filename()).startsWith("SC_",Qt::CaseInsensitive);
                return std::tuple{m.kind==ibeamsim::R33DataKind::total,!sigmaCalc,-m.publicationYear,
                                  std::abs(m.labAngleDegrees-angle),entry->path};
            };
            std::sort(candidates.begin(),candidates.end(),[&](auto *a,auto *b){return priority(a)<priority(b);});
            const auto target=targetName(reaction);
            const auto &element=targets.at(target).first;
            auto &schedules=catalogProject().section({"calculation","cross_section","elements",element,"isotopes",target,"channels"});
            toml::array ranges;
            std::vector<Range> occupied;
            for (const auto *candidate:candidates) {
                const auto &m=candidate->metadata;
                const auto selector=makeRange(*candidate,root,m.minimumKeV,m.maximumKeV);
                if (std::count_if(candidates.begin(),candidates.end(),[&](const auto *other) {
                    return sameFile(toml::node_view{selector},root,*other);
                })!=1)
                    continue;
                const auto gaps=uncovered(std::max(cutoff,m.minimumKeV),std::min(energy,m.maximumKeV),occupied);
                for (const auto &[lo,hi]:gaps) {
                    ranges.push_back(makeRange(*candidate,root,lo,hi));
                    occupied.emplace_back(lo,hi);
                }
                std::sort(occupied.begin(),occupied.end());
            }
            if (!ranges.empty())
                schedules.insert_or_assign(reaction,std::move(ranges));
        }
        crossSectionsChanged();
    } catch (const std::exception &exception) {
        error(QString::fromUtf8(exception.what()));
    }
}

void Window::refreshPlot() {
    refreshDefaultFitRegion();
    plot_->setFitScore(simulationFitScore());
    try {
        const auto experiment=project_.experiment();
        const bool lower=project_.section({"setup","detector","calibration"})["convention"].value_or("")==
                         std::string_view("channel_lower_edges");
        plot_->setData(&curves_,experiment.setup.measurements.front().detector,lower);
    } catch (const std::exception &) {
        // Keep the last valid calibration while a field is being edited.
    }
    if (elementEdges_ && elementEdges_->isChecked())
        refreshSurfaceEdges();
}

void Window::refreshSurfaceEdges() {
    const auto request=++edgeRequest_;
    if (!elementEdges_->isChecked()) {
        plot_->setSurfaceEdges({});
        return;
    }
    if (edgeInFlight_)
        return;
    edgeInFlight_=true;
    edgeJob_.setFuture(QtConcurrent::run([snapshot=project_,request]() mutable {
        EdgeResult result{request,{},{}};
        try {
            const auto experiment=snapshot.experiment();
            // The marker has no material path when a detector foil is absent.
            const bool hasFoil=!experiment.sample.foils.empty();
            if (!hasFoil)
                snapshot.section({"calculation","stopping"}).insert_or_assign("electronic_model","none");
            auto settings=snapshot.calculation(experiment);
            settings.straggling={};
            settings.scattering={};
            if (!hasFoil)
                settings.stopping.nuclear=ibeamsim::NuclearStoppingModel::none;
            const ibeamsim::IBeamEngine engine(std::move(settings));
            result.edges=engine.surface_edges(experiment);
        } catch (const std::exception &exception) {
            result.error=QString::fromUtf8(exception.what());
        }
        return result;
    }));
}

void Window::changed(QString status) {
    ++revision_;
    simulationWarnings_.clear();
    plotWarnings_->hide();
    dirty_=true;
    refreshTitle();
    refreshCatalog();
    refreshPlot();
    if (!running_) {
        plotStatus_->setToolTip({});
        plotStatus_->setText(curves_.contains("Simulated") ? "Inputs changed · press F6" : "Ready");
    }
    if (!status.isEmpty())
        statusBar()->showMessage(status,4000);
}

void Window::refreshTitle() {
    setWindowTitle((project_.file.empty() ? QString("Untitled") : displayPath(project_.file.filename()))+
                   (dirty_ ? " *  —  iBeamSim" : "  —  iBeamSim"));
}

void Window::error(const QString &message) {
    appendLog("Error",message);
    QWidget *parent = this;
    if (catalogDialog_ && catalogDialog_->isVisible())
        parent = catalogDialog_;
    QMessageBox::warning(parent,"iBeamSim",message);
}

void Window::appendLog(const char *level,const QString &message) {
    logEntries_.append(QString("%1 [%2] %3").arg(
        QDateTime::currentDateTime().toString("HH:mm:ss"),QString::fromLatin1(level),message));
}

void Window::showLog() {
    if (!logDialog_) {
        logDialog_=new QDialog(this);
        logDialog_->setWindowTitle("iBeamSim Log");
        logDialog_->resize(760,420);
        auto *layout=new QVBoxLayout(logDialog_);
        auto *text=new QPlainTextEdit(logDialog_);
        text->setReadOnly(true);
        text->setPlainText(logEntries_.join(QLatin1Char('\n')));
        text->moveCursor(QTextCursor::End);
        layout->addWidget(text,1);
        auto *actions=new QDialogButtonBox(QDialogButtonBox::Close,logDialog_);
        auto *copy=actions->addButton("Copy all",QDialogButtonBox::ActionRole);
        layout->addWidget(actions);
        connect(copy,&QPushButton::clicked,logDialog_,[this] {
            QApplication::clipboard()->setText(logEntries_.join('\n'));
        });
        connect(actions,&QDialogButtonBox::rejected,logDialog_,&QDialog::hide);
        logTimer_=new QTimer(logDialog_);
        logTimer_->setTimerType(Qt::PreciseTimer);
        logTimer_->setInterval(1000);
        const auto refresh=[this,text,count=logEntries_.size()]() mutable {
            if (!logDialog_->isVisible() || count==logEntries_.size())
                return;
            auto *bar=text->verticalScrollBar();
            const auto previous=bar->value();
            const bool follow=previous==bar->maximum();
            text->appendPlainText(logEntries_.mid(count).join('\n'));
            count=logEntries_.size();
            bar->setValue(follow ? bar->maximum() : previous);
        };
        connect(logTimer_,&QTimer::timeout,logDialog_,refresh);
        logTimer_->start();
    }
    logDialog_->show();
    logDialog_->raise();
    logDialog_->activateWindow();
}

bool Window::validFields() {
    if (auto *focused=focusWidget())
        focused->clearFocus();
    for (auto *editor:findChildren<QLineEdit *>())
        if (editor->property("configField").toBool() && editor->property("invalidField").toBool()) {
            error("Correct the highlighted numeric field.");
            return false;
        }
    return true;
}

void Window::open() {
    if (running_ || catalogJob_.isRunning()) {
        error("Wait for the current simulation or database scan to finish.");
        return;
    }
    const auto path=QFileDialog::getOpenFileName(this,"Open iBeamSim project",{},"iBeamSim (*.isim)");
    if (!path.isEmpty())
        openProject(path);
}

void Window::refreshRecentFiles() {
    recentFilesMenu_->clear();
    QSettings settings("iBeamLab","iBeamSim");
    auto paths = settings.value(recentProjectsKey).toStringList();
    if (paths.removeIf([](const QString &path) { return !QFileInfo(path).isFile(); }))
        settings.setValue(recentProjectsKey,paths);
    for (const auto &path : paths) {
        auto label = QDir::toNativeSeparators(path);
        label.replace("&","&&");
        auto *action = recentFilesMenu_->addAction(label,this,[this,path]{openProject(path);});
        action->setToolTip(QDir::toNativeSeparators(path));
    }
    if (paths.isEmpty())
        recentFilesMenu_->addAction("No recent projects")->setEnabled(false);
}

void Window::openProject(const QString &path) {
    if (running_ || catalogJob_.isRunning()) {
        error("Wait for the current simulation or database scan to finish.");
        return;
    }
    if (!validFields() || !confirmClose())
        return;
    QProgressDialog loading(QString("Opening %1…").arg(QFileInfo(path).fileName()),{},0,0,this,
                            Qt::Dialog | Qt::CustomizeWindowHint | Qt::WindowTitleHint);
    loading.setWindowTitle("Loading project");
    loading.setWindowModality(Qt::WindowModal);
    loading.setCancelButton(nullptr);
    loading.setMinimumDuration(0);
    loading.show();
    QApplication::processEvents(QEventLoop::ExcludeUserInputEvents);
    QString failure;
    try {
        auto project=Project::open(localPath(path));
        auto curves=project.spectra();
        delete takeCentralWidget();
        settings_=nullptr;
        available_=nullptr;
        angle_=nullptr;
        project_=std::move(project);
        curves_=std::move(curves);
        uncertaintyReport_=readUncertaintyReport(project_);
        catalog_={};
        ++revision_;
        dirty_=false;
        buildUi();
        rememberProject(project_.file);
        prepareProjectCatalog();
    } catch (const std::exception &exception) {
        failure=QString::fromUtf8(exception.what());
    }
    loading.close();
    if (!failure.isEmpty())
        error(failure);
}

bool Window::save(bool choose) {
    if (fitState_)
        return false;
    if (!validFields())
        return false;
    auto destination=project_.file;
    if (choose || destination.empty()) {
        const auto selection=QFileDialog::getSaveFileName(this,"Save iBeamSim project",
            displayPath(destination),"iBeamSim (*.isim)");
        if (selection.isEmpty())
            return false;
        destination=localPath(selection);
        if (!destination.has_extension())
            destination.replace_extension(".isim");
    }
    try {
        if (project_.document.contains("fitting"))
            storeFittingSettings();
        auto snapshot=project_;
        snapshot.document.erase("spectra");
        for (const auto &[name,counts]:curves_)
            snapshot.putSpectrum(name,counts);
        snapshot.save(destination);
        project_.file=destination;
        rememberProject(project_.file);
        dirty_=false;
        refreshTitle();
        statusBar()->showMessage("Project saved",4000);
        return true;
    } catch (const std::exception &exception) {
        error(QString::fromUtf8(exception.what()));
        return false;
    }
}

bool Window::confirmClose() {
    if (!dirty_)
        return true;
    const auto choice=QMessageBox::question(this,"Save changes?","Save the current project before closing it?",
        QMessageBox::Save|QMessageBox::Discard|QMessageBox::Cancel,QMessageBox::Save);
    return choice==QMessageBox::Discard || (choice==QMessageBox::Save && save(false));
}

void Window::closeEvent(QCloseEvent *event) {
    if (running_) {
        error("Wait for the current simulation to finish before closing.");
        event->ignore();
    } else if (dirty_ ? confirmClose() :
        QMessageBox::question(this,"Close iBeamSim?","Are you sure you want to close iBeamSim?",
                              QMessageBox::Yes|QMessageBox::No,QMessageBox::No)==QMessageBox::Yes) {
        QSettings("iBeamLab","iBeamSim").setValue("window/geometry",saveGeometry());
        event->accept();
    } else {
        event->ignore();
    }
}

void Window::simulate() {
    if (running_ || !validFields())
        return;
    running_=true;
    runningRevision_=revision_;
    simulateAction_->setEnabled(false);
    startFitAction_->setEnabled(false);
    uncertaintyAction_->setEnabled(false);
    stopCalculationAction_->setEnabled(true);
    simulationStop_.emplace();
    simulationWarnings_.clear();
    plotWarnings_->hide();
    plotStatus_->setToolTip({});
    plotStatus_->setText("Calculating…");
    appendLog("Info","Spectrum calculation started");
    simulationJob_.setFuture(QtConcurrent::run([snapshot=project_,capture=elements_->isChecked(),token=simulationStop_->get_token()] {
        Simulation output;
        try {
            if (token.stop_requested())
                return output;
            const auto experiment=snapshot.experiment();
            experiment.validate();
            ibeamsim::IBeamEngine engine(snapshot.calculation(experiment));
            const std::stop_callback cancel(token,[&engine]{engine.request_stop();});
            auto results=engine.simulate_batch(std::span(&experiment,1),capture);
            output.result=std::move(results.front());
            if (output.result.failure)
                output.error=QString::fromStdString(output.result.failure->message);
        } catch (const std::exception &error) {
            output.error=QString::fromUtf8(error.what());
        }
        return output;
    }));
}

void Window::readMeasured() {
    if (fitState_)
        return;
    const auto projectDirectory=project_.file.empty() ? QString{} : displayPath(project_.file.parent_path());
    QString folder=QDir(projectDirectory).filePath("spectra");
    if (!QDir(folder).exists())
        folder=QDir("isim/spectra").exists() ? QDir("isim/spectra").absolutePath() : projectDirectory;
    const auto path=QFileDialog::getOpenFileName(this,"Add experimental spectrum",folder,
                                               "Spectrum (*.csv *.txt *.dat);;All files (*)");
    if (path.isEmpty())
        return;
    try {
        importMeasured(path);
    } catch (const std::exception &exception) {
        error(QString::fromUtf8(exception.what()));
    }
}

void Window::importMeasured(const QString &path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly))
        throw std::runtime_error(file.errorString().toStdString());
    const auto bytes=file.readAll();
    if (file.error()!=QFileDevice::NoError)
        throw std::runtime_error(file.errorString().toStdString());
    QStringDecoder decoder(QStringDecoder::Utf8);
    QString input=decoder(bytes);
    if (decoder.hasError())
        input=QString::fromLatin1(bytes);
    static const QRegularExpression timing(
        R"(^\s*(real|live)\s+time\s*:\s*([+\-\d.eE]+)\s*(s|ms|[uµμ]s)\s*$)",
        QRegularExpression::CaseInsensitiveOption);
    static const QRegularExpression timePrefix(R"(^(real|live)\s+time\b)",
                                               QRegularExpression::CaseInsensitiveOption);
    static const QRegularExpression columns("[,;\\s]+");
    std::optional<double> realTime, liveTime;
    ibeamcore::Counts counts;
    int row=0;
    for (auto line:QStringView(input).split(u'\n')) {
        ++row;
        line=line.trimmed();
        if (line.isEmpty() || line.startsWith(u'#'))
            continue;
        if (line.compare(u"end",Qt::CaseInsensitive)==0)
            break;
        const auto text=line.toString();
        if (timePrefix.match(text).hasMatch()) {
            const auto time=timing.match(text);
            bool ok=false;
            const double value=time.captured(2).toDouble(&ok);
            auto &duration=time.captured(1).compare("real",Qt::CaseInsensitive)==0 ? realTime : liveTime;
            if (!counts.empty() || !time.hasMatch() || !ok || !std::isfinite(value) || value<0. || duration)
                throw std::invalid_argument(QString("Invalid acquisition time at row %1.").arg(row).toStdString());
            const auto unit=time.captured(3).toLower();
            duration=value*(unit=="s" ? 1. : unit=="ms" ? 1.e-3 : 1.e-6);
            continue;
        }
        const auto fields=text.split(columns,Qt::SkipEmptyParts);
        bool ok=false;
        const auto value=fields.value(fields.size()==2 ? 1 : 0).toDouble(&ok);
        if (counts.empty() && fields.join(" ").contains("count",Qt::CaseInsensitive) && !ok)
            continue;
        if (!ok || !std::isfinite(value) || value<0. || fields.size()>2)
            throw std::invalid_argument(QString("Expected counts or channel/count pairs at row %1.").arg(row).toStdString());
        if (fields.size()==2) {
            bool validChannel=false;
            const auto channel=fields[0].toULongLong(&validChannel);
            if (!validChannel || channel!=counts.size())
                throw std::invalid_argument(QString("Expected consecutive zero-based channels at row %1.").arg(row).toStdString());
        }
        counts.push_back(value);
    }
    if (counts.empty())
        throw std::invalid_argument("The file contains no counts.");
    auto &acquisition=project_.section({"setup","acquisition"});
    if ((liveTime || realTime) && liveTime.value_or(acquisition["live_time_s"].value_or(0.)) >
                              realTime.value_or(acquisition["real_time_s"].value_or(0.)))
        throw std::invalid_argument("Live time cannot exceed real time.");
    for (const auto &[key,value]:{std::pair{"real_time_s",realTime},std::pair{"live_time_s",liveTime}}) {
        if (!value)
            continue;
        acquisition.insert_or_assign(key,*value);
        for (auto *editor:settings_->widget(0)->findChildren<QLineEdit *>())
            if (editor->property("setupKey").toString()==QString::fromLatin1(key)) {
                editor->setText(number(*value));
                editor->setProperty("invalidField",false);
                editor->setStyleSheet({});
            }
    }
    curves_["Experimental"]=std::move(counts);
    if (auto *fitting=project_.document["fitting"].as_table())
        fitting->erase("result");
    changed("Experimental spectrum imported");
}

void Window::exportCsv() {
    if (curves_.empty())
        return;
    auto path=QFileDialog::getSaveFileName(this,"Export raw spectra",{},"CSV (*.csv)");
    if (path.isEmpty())
        return;
    if (QFileInfo(path).suffix().isEmpty())
        path+=".csv";
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly|QIODevice::Text)) {
        error(file.errorString());
        return;
    }
    QTextStream stream(&file);
    stream.setRealNumberPrecision(16);
    stream << "Channel";
    std::size_t width=0;
    for (const auto &[name,curve]:curves_) {
        auto label=qtext(name);
        label.replace("\"","\"\"");
        stream << ",\"" << label << '"';
        width=std::max(width,curve.size());
    }
    stream << '\n';
    for (std::size_t channel=0;channel<width;++channel) {
        stream << static_cast<qulonglong>(channel);
        for (const auto &[name,curve]:curves_) {
            stream << ',';
            if (channel<curve.size())
                stream << curve[channel];
        }
        stream << '\n';
    }
    stream.flush();
    if (!file.commit())
        error(file.errorString());
}

bool Window::smokeTest() {
    SpectrumRate rate;
    if (rate.current(1.,10)!=10. || rate.current(4.,40)!=10. ||
        rate.current(6.,90)!=16. || std::abs(rate.current(7.,100)-16.)>1e-12)
        return false;
    settings_->setCurrentIndex(1);
    auto *page=qobject_cast<QScrollArea *>(settings_->currentWidget());
    auto *combo=page ? page->findChild<QComboBox *>("crossSectionWeighting") : nullptr;
    auto *order=page ? page->findChild<QSpinBox *>("cumulantPerturbationOrder") : nullptr;
    auto *retained=page ? page->findChild<QComboBox *>("retainedCumulants") : nullptr;
    if (!combo || !order || order->value()!=0 || !retained || retained->currentData().toInt()!=0)
        return false;
    auto &transport=project_.section({"calculation","transport"});
    order->setValue(3);
    retained->setCurrentIndex(retained->findData(4));
    if (transport["cumulant_perturbation_order"].value_or(0u)!=3u ||
        transport["retained_cumulants"].value_or(0u)!=4u)
        return false;
    const int selection=combo->currentIndex();
    auto *bar=page->verticalScrollBar();
    const int vertical=bar->value();
    bar->setValue(bar->minimum());
    const QPointF position=combo->rect().center();
    QWheelEvent wheel(position,combo->mapToGlobal(position),{},QPoint(0,-120),
                      Qt::NoButton,Qt::NoModifier,Qt::NoScrollPhase,false);
    QCoreApplication::sendEvent(combo,&wheel);
    if (combo->currentIndex()!=selection ||
        (bar->maximum()>bar->minimum() && bar->value()==bar->minimum()))
        return false;
    bar->setValue(vertical);
    const auto workers=fitWorkers_->value();
    const QPointF spinPosition=fitWorkers_->rect().center();
    QWheelEvent spinWheel(spinPosition,fitWorkers_->mapToGlobal(spinPosition),{},QPoint(0,120),
                          Qt::NoButton,Qt::NoModifier,Qt::NoScrollPhase,false);
    QCoreApplication::sendEvent(fitWorkers_,&spinWheel);
    if (fitWorkers_->value()!=workers)
        return false;
    settings_->setCurrentIndex(0);
    if (findChildren<QStatusBar *>().size()!=1 || plotStatus_->parentWidget()!=statusBar())
        return false;
    auto *geometryButton=findChild<QPushButton *>("detectorGeometry");
    if (!geometryButton || geometricalStraggling_->isChecked())
        return false;
    QTimer::singleShot(0,this,[this] {
        auto *dialog=qobject_cast<QDialog *>(QApplication::activeModalWidget());
        if (!dialog)
            return;
        if (auto *width=dialog->findChild<QDoubleSpinBox *>("aperture_width_mm")) {
            width->setValue(2.);
            dialog->accept();
        } else {
            dialog->reject();
        }
    });
    geometryButton->click();
    if (!geometricalStraggling_->isChecked() ||
        project_.calculation(project_.experiment()).measurements.front().acceptance.apertureWidthMm!=2.)
        return false;
    project_.section({"setup","geometry","acceptance"}).insert_or_assign("aperture_width_mm",0.);
    refreshGeometricalStraggling();
    auto *tools=findChild<QToolBar *>("projectCalculationTools");
    if (!tools || toolBarArea(tools)!=Qt::LeftToolBarArea ||
        !tools->actions().contains(simulateAction_) ||
        !tools->actions().contains(stopCalculationAction_) || stopCalculationAction_->isEnabled())
        return false;
    const bool depthProfileVisible=sampleViewAction_->isChecked();
    sampleViewAction_->trigger();
    if (sampleViewAction_->isChecked()==depthProfileVisible ||
        depthProfile_->isVisible()==depthProfileVisible)
        return false;
    sampleViewAction_->trigger();
    if (sampleViewAction_->isChecked()!=depthProfileVisible)
        return false;
    QEventLoop calculationLoop;
    connect(&simulationJob_,&QFutureWatcher<Simulation>::finished,&calculationLoop,&QEventLoop::quit);
    QTimer::singleShot(5000,&calculationLoop,&QEventLoop::quit);
    simulateAction_->trigger();
    if (!running_ || !stopCalculationAction_->isEnabled())
        return false;
    stopCalculationAction_->trigger();
    if (running_)
        calculationLoop.exec();
    if (running_ || stopCalculationAction_->isEnabled() || plotStatus_->text()!="Calculation stopped")
        return false;
    showLog();
    const auto *logged=logDialog_->findChild<QPlainTextEdit *>();
    if (!logged || !logged->isReadOnly() || !logged->toPlainText().contains("Calculation stopped"))
        return false;
    logDialog_->hide();
    // Exercise the same project mapping, engine entry point, and widgets used by F6.
    const auto experiment=project_.experiment();
    experiment.validate();
    ibeamsim::IBeamEngine engine(project_.calculation(experiment));
    if (engine.provenance().find(";cumulant-perturbation-order=3;")==std::string::npos)
        return false;
    auto result=engine.simulate_batch(std::span(&experiment,1),true).front();
    if (result.failure || result.spectra.empty() || result.spectra.front().counts.empty())
        return false;
    curves_["Simulated"]=std::move(result.spectra.front().counts);
    for (auto &entry : result.elemental_spectra)
        curves_[entry.element+"-Contribution"] = std::move(entry.counts);
    elements_->setChecked(true);
    refreshPlot();
    const auto unzoomed=plot_->grab().toImage();
    QEventLoop edgeLoop;
    connect(&edgeJob_,&QFutureWatcher<EdgeResult>::finished,&edgeLoop,&QEventLoop::quit);
    QTimer::singleShot(5000,&edgeLoop,&QEventLoop::quit);
    elementEdges_->setChecked(true);
    if (edgeInFlight_)
        edgeLoop.exec();
    if (edgeInFlight_ || plot_->grab().toImage()==unzoomed) {
        qWarning() << "Elemental edge overlay did not render" << elementEdges_->toolTip();
        return false;
    }
    elementEdges_->setChecked(false);
    if (plot_->grab().toImage()!=unzoomed) {
        qWarning() << "Elemental edge overlay did not clear";
        return false;
    }
    const QPointF center=plot_->rect().center();
    QWheelEvent scroll(center,plot_->mapToGlobal(center),QPoint(0,48),{},
                       Qt::NoButton,Qt::NoModifier,Qt::ScrollUpdate,false);
    QCoreApplication::sendEvent(plot_,&scroll);
    if (plot_->grab().toImage()==unzoomed)
        return false;
    QWheelEvent scrollOut(center,plot_->mapToGlobal(center),QPoint(0,-480),{},
                          Qt::NoButton,Qt::NoModifier,Qt::ScrollUpdate,false);
    QCoreApplication::sendEvent(plot_,&scrollOut);
    if (plot_->grab().toImage()!=unzoomed)
        return false;
    plot_->reset();
    if (plot_->grab().toImage()!=unzoomed)
        return false;
    const auto start=center-QPointF(90.,65.), end=center+QPointF(90.,65.);
    QMouseEvent press(QEvent::MouseButtonPress,start,plot_->mapToGlobal(start),
                      Qt::LeftButton,Qt::LeftButton,Qt::NoModifier);
    QMouseEvent release(QEvent::MouseButtonRelease,end,plot_->mapToGlobal(end),
                        Qt::LeftButton,Qt::NoButton,Qt::NoModifier);
    QCoreApplication::sendEvent(plot_,&press);
    QCoreApplication::sendEvent(plot_,&release);
    if (plot_->grab().toImage()==unzoomed)
        return false;
    plot_->reset();
    QTemporaryDir directory;
    if (!directory.isValid())
        return false;
    const auto source=sigmaCalcRequest("Si-28","pp0",170.2);
    const auto converted=sigmaCalcR33(R"json({
        "format":"r33json-0.1",
        "datasets":[{
            "Version":"R33","Source":"SigmaCalc 2.0 (2024)","Reaction":"28Si(p,p0)28Si",
            "Distribution":"Energy","Units":"mb","Theta":170.2,
            "Zeds":[1,14,1,14],"Qvalue":[0,0,0,0],
            "Data":[[1000,0,255,0],[1500,0,87,0]]
        }]
    })json",source);
    const auto generated=directory.filePath("SC_Si28_pp0_170.2.r33");
    {
        QFile file(generated);
        if (!file.open(QIODevice::WriteOnly) || file.write(converted)!=converted.size())
            return false;
    }
    const auto generatedInfo=ibeamsim::inspect_r33(localPath(generated));
    if (generatedInfo.reaction!="28Si(p,p)28Si" || generatedInfo.labAngleDegrees!=170.2 ||
        generatedInfo.minimumKeV!=1000. || generatedInfo.maximumKeV!=1500. ||
        generatedInfo.publicationYear!=2024 || !QFile::remove(generated))
        return false;
    auto copy=project_;
    copy.putSpectrum("Simulated",curves_.at("Simulated"));
    const auto path=localPath(directory.filePath("roundtrip.isim"));
    copy.save(path);
    auto reopened=Project::open(path);
    const auto &reopenedTransport=reopened.section({"calculation","transport"});
    if (reopenedTransport["retained_cumulants"].value_or(0u)!=4u ||
        reopened.calculation(reopened.experiment()).transport.retainedCumulants!=4 ||
        reopenedTransport["cumulant_perturbation_order"].value_or(0u)!=3u ||
        reopened.calculation(reopened.experiment()).transport.cumulantPerturbationOrder!=3 ||
        reopened.spectra().at("Simulated") != curves_.at("Simulated") || result.elemental_spectra.empty())
        return false;
    const auto database=localPath(directory.path());
    const auto file=database / "test-cu63.r33";
    const auto writeTable=[&](const fs::path &path,const QByteArray &reaction,const QByteArray &units,
                              int first,int last,int year) {
        QFile table(displayPath(path));
        const auto text="Version: R33\nReaction: "+reaction+"\nDistribution: Energy\nSource: Test ("+
            QByteArray::number(year)+")\nTheta: 155\nUnits: "+units+"\nData:\n"+
            QByteArray::number(first)+" 0 250 0\n"+QByteArray::number(last)+" 0 250 0\nEndData:\n";
        return table.open(QIODevice::WriteOnly) && table.write(text)==text.size();
    };
    if (!writeTable(file,"63Cu(1H,p0)63Cu","mb",10,2500,2024) ||
        !writeTable(database/"SC_cu63.r33","63Cu(p,p)63Cu","mb",500,1500,2019) ||
        !writeTable(database/"total.r33","63Cu(p,p)63Cu","tot",10,2500,2025) ||
        !writeTable(database/"natural.r33","natCu(p,p)natCu","mb",500,1500,2025) ||
        !writeTable(database/"inclusive.r33","63Cu(p,x)63Cu","tot",10,2500,2025))
        return false;
    const auto metadata=ibeamsim::inspect_r33(file);
    if (!metadata.channel.elastic() || metadata.reaction!="63Cu(p,p)63Cu" ||
        metadata.publicationYear!=2024 || metadata.maximumKeV!=2500. || !angleMatches(metadata.labAngleDegrees,155.))
        return false;
    ibeamsim::R33Selection integrated;
    integrated.file=database/"total.r33";
    try {
        ibeamsim::R33CrossSection rejected(std::vector{integrated});
        return false;
    } catch (const std::runtime_error &error) {
        if (std::string_view(error.what()).find("explicit opt-in")==std::string_view::npos)
            return false;
    }
    constexpr double cosine=-.96;
    const auto testQuery=[](const ibeamsim::ReactionChannel &channel,double angleCosine) {
        constexpr double energy=1000.;
        constexpr auto first=ibeamsim::DetectedProduct::first;
        const auto solutions=ibeamsim::two_body(channel,first,energy,angleCosine);
        return ibeamsim::CrossSectionQuery{channel,first,energy,angleCosine,solutions.values[0],solutions.size};
    };
    integrated.assumeIsotropicCM=true;
    const ibeamsim::R33CrossSection inferred(std::vector{integrated});
    const auto query=testQuery(metadata.channel,cosine);
    if (std::abs(inferred.mb_per_sr(query)-250.*query.solution.solidAngleJacobian/(4.*std::numbers::pi))>1e-10)
        return false;
    ibeamsim::R33Selection natural;
    natural.file=database/"natural.r33";
    const ibeamsim::R33CrossSection mixture(std::vector{natural});
    const auto sourceCosine=std::cos(155.*std::numbers::pi/180.);
    double weightedYield=0.;
    for (const auto &isotope:ibeamcore::natural_isotopes("Cu")) {
        const auto target=ibeamsim::ion("Cu",isotope.massNumber);
        const auto h=metadata.channel.projectile;
        weightedYield+=isotope.fraction*mixture.mb_per_sr(testQuery({h,target,h,target},sourceCosine));
    }
    if (std::abs(weightedYield-250.)>1e-10)
        return false;
    auto &cross=reopened.section({"calculation","cross_section"});
    cross.insert_or_assign("r33_folder",utf8Path(database));
    auto &channels=reopened.section({"calculation","cross_section","elements","Cu","isotopes","63Cu","channels"});
    channels.insert("63Cu(p,p)63Cu",toml::array{toml::table{{"file","test-cu63.r33"},
                    {"energy_min_kev",10.},{"energy_max_kev",2500.}}});
    const auto reopenedExperiment=reopened.experiment();
    const auto calculation=reopened.calculation(reopenedExperiment);
    if (!calculation.crossSection.provider)
        return false;
    ibeamsim::IBeamEngine custom(calculation);
    const auto customResult=custom.simulate_batch(std::span(&reopenedExperiment,1),false);
    if (customResult.front().failure || customResult.front().spectra.empty() ||
        customResult.front().spectra.front().counts==curves_.at("Simulated"))
        return false;
    project_.section({"calculation","cross_section"}) = cross;
    for (int attempt=0;attempt<2;++attempt) {
        QPromise<Catalog> promise;
        const auto future=promise.future();
        promise.start();
        scanCatalog(promise,database,std::make_shared<std::atomic_bool>(false));
        promise.finish();
        catalog_=future.result();
        if (catalog_.entries.size()!=4 || catalog_.diagnostics.size()!=1)
            return false;
    }
    if (qApp->windowIcon().isNull())
        return false;
    tolerance_->setValue(10.);
    project_.section({"calculation","cross_section"}).erase("elements");
    autoSelectCrossSections();
    const auto *selected=channelsFor(project_,"Cu","63Cu");
    if (!selected)
        return false;
    const auto *ranges=(*selected)["63Cu(p,p)63Cu"].as_array();
    if (!ranges || ranges->size()!=3)
        return false;
    const auto preferred=toml::node_view{(*ranges)[0]};
    if (preferred["file"].value_or(std::string{})!="SC_cu63.r33" || preferred["energy_min_kev"].value_or(0.)!=500.)
        return false;
    const auto below=toml::node_view{(*ranges)[1]};
    const auto above=toml::node_view{(*ranges)[2]};
    if (below["energy_max_kev"].value_or(0.)!=499. ||
        above["energy_min_kev"].value_or(0.)!=preferred["energy_max_kev"].value_or(0.)+1. ||
        uncovered(10.,2000.,{{1338.,2000.}})!=std::vector<Range>{{10.,1337.}})
        return false;
    const auto selectedExperiment=project_.experiment();
    if (!project_.calculation(selectedExperiment).crossSection.provider)
        return false;
    auto invalid=project_;
    auto *overlapping=invalid.section({"calculation","cross_section","elements","Cu","isotopes","63Cu","channels"})
        ["63Cu(p,p)63Cu"].as_array();
    overlapping->push_back(toml::table{{"file","test-cu63.r33"},
        {"energy_min_kev",400.},{"energy_max_kev",600.}});
    try {
        invalid.calculation(selectedExperiment);
        return false;
    } catch (const std::runtime_error &error) {
        if (std::string_view(error.what()).find("overlapping")==std::string_view::npos)
            return false;
    }
    invalid.section({"calculation","cross_section"}).insert_or_assign("include_elastic",false);
    ibeamsim::IBeamEngine missingEngine(invalid.calculation(selectedExperiment));
    const auto missing=missingEngine.preflight(selectedExperiment);
    if (std::none_of(missing.begin(),missing.end(),[](const auto &diagnostic) {
        return diagnostic.severity==ibeamsim::DiagnosticSeverity::error && diagnostic.code=="cross_section.missing";
    }))
        return false;
    if (!missingEngine.simulate_batch(std::span(&selectedExperiment,1),false).front().failure)
        return false;
    const std::array missingBatch{selectedExperiment,selectedExperiment};
    for (const auto &result:missingEngine.simulate_batch(missingBatch,false))
        if (!result.failure || std::none_of(result.diagnostics.begin(),result.diagnostics.end(),[](const auto &diagnostic) {
            return diagnostic.code=="cross_section.missing";
        }))
            return false;
    refreshCatalog();
    catalogDialog_->show();
    QCoreApplication::processEvents();
    const auto selectedFile=std::find_if(catalog_.entries.begin(),catalog_.entries.end(),
        [&](const auto &entry){return entry.path==file;});
    if (selectedFile!=catalog_.entries.end())
        revealSelectedCrossSection(static_cast<std::size_t>(selectedFile-catalog_.entries.begin()));
    const bool browserReady = catalogDialog_->isVisible() && available_->topLevelItemCount()==1 &&
        selected_->topLevelItemCount()==3 && crossSectionSummary_->topLevelItemCount()==3 &&
        crossSectionSummary_->topLevelItem(0)->childCount()==3 &&
        crossSectionSummary_->topLevelItem(1)->child(0)->text(0)=="default_rbs" &&
        selected_->currentItem() && selected_->currentItem()->text(0)=="test-cu63.r33";
    catalogDialog_->hide();
    if (!browserReady)
        return false;
    const auto tooltip=r33HeaderTooltip(selected_->currentItem()->data(0,r33PathRole).toString());
    if (!tooltip.contains("Version: R33") || !tooltip.contains("Source: Test") || tooltip.contains("0 250 0"))
        return false;
    auto *manage=findChild<QPushButton *>("manageCrossSections");
    auto *screen=catalogDialog_->findChild<QComboBox *>("rutherfordScreening");
    auto *saveSettings=catalogDialog_->findChild<QPushButton *>("saveCrossSectionSettings");
    auto *weighting=findChild<QComboBox *>("crossSectionWeighting");
    const auto *stragglingGroup=weighting ? qobject_cast<QGroupBox *>(weighting->parentWidget()) : nullptr;
    if (!manage || !screen || !saveSettings || !stragglingGroup || stragglingGroup->title()!="Straggling" ||
        catalogDialog_->findChild<QComboBox *>("crossSectionWeighting")) {
        qWarning() << "Cross-section weighting is missing from the Straggling group";
        return false;
    }
    const int initialWeighting=weighting->currentIndex();
    weighting->setCurrentIndex(weighting->findData(QStringLiteral("fast")));
    weighting->setCurrentIndex(weighting->findData(QStringLiteral("gaussian_lookup")));
    if (project_.section({"calculation","cross_section"})["weighting"].value_or(std::string{})!="gaussian_lookup") {
        qWarning() << "Cross-section weighting did not update the project";
        return false;
    }
    const auto committed=project_.section({"calculation","cross_section"});
    const auto savedPath=project_.file;
    const auto revision=revision_;
    const std::string newScreening=committed["rutherford_screening"].value_or("")=="lecuyer" ? "andersen" : "lecuyer";
    QTimer::singleShot(0,catalogDialog_,[&] {
        screen->setCurrentText(qtext(newScreening));
        catalogDialog_->reject();
    });
    manage->click();
    if (project_.section({"calculation","cross_section"})!=committed || revision_!=revision)
        return false;
    QTimer::singleShot(0,catalogDialog_,[&] {
        screen->setCurrentText(qtext(newScreening));
        saveSettings->click();
    });
    manage->click();
    if (project_.section({"calculation","cross_section"})["rutherford_screening"].value_or("")!=newScreening ||
        project_.section({"calculation","cross_section"})["weighting"].value_or(std::string{})!="gaussian_lookup" ||
        project_.file!=savedPath || revision_!=revision+1 || !dirty_)
        return false;
    weighting->setCurrentIndex(initialWeighting);
    if (!smokeFit(localPath(directory.filePath("fitting.isim"))))
        return false;
    const auto measuredPath=directory.filePath("experimental.dat");
    QFile measured(measuredPath);
    const auto measuredText=QString("Real time: 763420000 µs\nLive time: 703220000 µs\n"
                                    "channel counts\n0\t5\n1\t12\nend\n").toLatin1();
    if (!measured.open(QIODevice::WriteOnly) || measured.write(measuredText)!=measuredText.size())
        return false;
    measured.close();
    importMeasured(measuredPath);
    const auto acquisition=project_.experiment().setup.measurements.front().acquisition;
    if (curves_.at("Experimental")!=ibeamcore::Counts{5.,12.} ||
        std::abs(acquisition.realTime-763.42)>1e-10 || std::abs(acquisition.liveTime-703.22)>1e-10)
        return false;
    const auto image=grab();
    const auto capture=qEnvironmentVariable("IBEAMSIM_GUI_SMOKE_IMAGE");
    if (image.isNull() || (!capture.isEmpty() && !image.save(capture)))
        return false;

    QSettings preferences("iBeamLab","iBeamSim");
    const auto recent=preferences.value(recentProjectsKey);
    bool sawLoading=false;
    QTimer observe;
    observe.setSingleShot(true);
    connect(&observe,&QTimer::timeout,this,[&] {
        const auto dialogs=findChildren<QProgressDialog *>();
        sawLoading=isVisible() && std::any_of(dialogs.begin(),dialogs.end(),[](auto *dialog) {
            return dialog->isVisible() && dialog->windowTitle()=="Loading project";
        });
    });
    observe.start(0);
    dirty_=false;
    openProject(displayPath(path));
    if (recent.isValid())
        preferences.setValue(recentProjectsKey,recent);
    else
        preferences.remove(recentProjectsKey);
    if (!sawLoading || !isVisible() || project_.file!=path)
        return false;

    LayerDialog layer({1000.,0.,0.,0.,{{"Si",1.,{}}}},this);
    auto *composition=layer.findChild<QTreeWidget *>("layerComposition");
    auto *layerActions=layer.findChild<QDialogButtonBox *>();
    if (!composition || !layerActions)
        return false;
    bool naturalPrefilled=false;
    QTimer::singleShot(0,&layer,[&] {
        QTimer::singleShot(0,&layer,[] {
            if (auto *dialog=qobject_cast<QDialog *>(QApplication::activeModalWidget())) {
                auto *copper=dialog->findChild<QPushButton *>("element.Cu");
                auto *oganesson=dialog->findChild<QPushButton *>("element.Og");
                if (copper && oganesson && !oganesson->isEnabled())
                    copper->click();
                else
                    dialog->reject();
            }
        });
        composition->itemDoubleClicked(composition->topLevelItem(0),0);
        QTimer::singleShot(0,&layer,[&] {
            if (auto *dialog=qobject_cast<QDialog *>(QApplication::activeModalWidget())) {
                auto *table=dialog->findChild<QTableWidget *>("isotopeAbundances");
                auto *actions=dialog->findChild<QDialogButtonBox *>();
                if (!table || !actions || table->rowCount()!=static_cast<int>(ibeamcore::isotope_data("Cu").size())) {
                    dialog->reject();
                    return;
                }
                const auto natural=ibeamcore::natural_isotopes("Cu");
                for (int row=0;row<table->rowCount();++row) {
                    const auto name=table->item(row,0)->text();
                    auto *abundance=table->item(row,1);
                    if (name=="63Cu")
                        naturalPrefilled=std::abs(abundance->text().toDouble()-100*natural.front().fraction)<1e-10;
                    abundance->setText(name=="63Cu" ? "75" : name=="65Cu" ? "25" : "0");
                }
                actions->button(QDialogButtonBox::Ok)->click();
            }
        });
        composition->itemClicked(composition->topLevelItem(0),2);
        layerActions->button(QDialogButtonBox::Ok)->click();
    });
    if (layer.exec()!=QDialog::Accepted || !naturalPrefilled || layer.layer.species.front().element!="Cu" ||
        !ibeamcore::same_isotopes(layer.layer.species.front().isotopes,std::array{ibeamcore::Isotope{63,.75},
                                                                               ibeamcore::Isotope{65,.25}}))
        return false;
    auto *projectile=findChild<QPushButton *>("beamProjectile");
    if (!projectile)
        return false;
    QTimer::singleShot(0,this,[] {
        if (auto *dialog=qobject_cast<QDialog *>(QApplication::activeModalWidget())) {
            auto *helium=dialog->findChild<QPushButton *>("element.He");
            auto *isotopes=dialog->findChild<QComboBox *>("projectileIsotope");
            auto *buttons=dialog->findChild<QDialogButtonBox *>();
            if (!helium || !isotopes || !buttons) {
                dialog->reject();
                return;
            }
            helium->click();
            const auto index=isotopes->findData(3);
            if (index<0)
                dialog->reject();
            else {
                isotopes->setCurrentIndex(index);
                buttons->button(QDialogButtonBox::Ok)->click();
            }
        }
    });
    projectile->click();
    return projectile->text()=="3He" && project_.experiment().setup.measurements.front().beam.particle=="3He";
}
}











