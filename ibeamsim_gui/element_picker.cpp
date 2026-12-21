#include "element_picker.h"

#include <ibeamcore/isotopes.h>
#include <ibeamsim/kinematics.h>

#include <QButtonGroup>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QFontMetrics>
#include <QGridLayout>
#include <QLabel>
#include <QPushButton>
#include <QStringList>
#include <QVBoxLayout>

#include <algorithm>
#include <stdexcept>

namespace ibeamsim_gui {
namespace {
constexpr const char *periods[] = {
    "H . . . . . . . . . . . . . . . . He",
    "Li Be . . . . . . . . . . B C N O F Ne",
    "Na Mg . . . . . . . . . . Al Si P S Cl Ar",
    "K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr",
    "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe",
    "Cs Ba 57–71 Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn",
    "Fr Ra 89–103 Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og",
    ". . . La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu",
    ". . . Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr",
};

int supportedAtomicNumber(const QString &symbol) {
    if (symbol.isEmpty())
        return 0;
    try {
        return ibeamcore::atomic_number(symbol.toStdString());
    } catch (const std::invalid_argument &) {
        return 0;
    }
}

int preferredMass(const std::string &symbol) {
    const auto natural=ibeamcore::natural_isotopes(symbol);
    if (!natural.empty())
        return std::max_element(natural.begin(),natural.end(),[](auto a,auto b) {
            return a.fraction<b.fraction;
        })->massNumber;
    return ibeamcore::isotope_data(symbol).front().massNumber;
}

QString pick(QWidget *parent, const QString &current, bool projectile, const QStringList &excluded = {}) {
    QDialog dialog(parent);
    dialog.setWindowTitle(projectile ? "Select a projectile" : "Select an element");
    auto *layout=new QVBoxLayout(&dialog);
    auto *grid=new QGridLayout;
    grid->setSpacing(4);
    grid->setRowMinimumHeight(7,12);
    layout->addLayout(grid);
    auto *group=new QButtonGroup(&dialog);
    QString selected;
    int currentZ=0, currentMass=0;
    if (projectile) {
        try {
            const auto beam=ibeamsim::ion(current.toStdString());
            currentZ=beam.atomicNumber;
            currentMass=beam.massNumber;
        } catch (const std::invalid_argument &) {
            // An invalid project value can be replaced using the picker.
        }
    } else {
        currentZ=supportedAtomicNumber(current);
    }
    auto *actions=new QDialogButtonBox(projectile ? QDialogButtonBox::Ok|QDialogButtonBox::Cancel
                                                 : QDialogButtonBox::Cancel);
    QComboBox *isotope=nullptr;
    QLabel *isotopeLabel=nullptr;
    if (projectile) {
        auto *row=new QHBoxLayout;
        isotopeLabel=new QLabel("Isotope");
        isotope=new QComboBox;
        isotope->setObjectName("projectileIsotope");
        isotopeLabel->setBuddy(isotope);
        row->addWidget(isotopeLabel);
        row->addWidget(isotope,1);
        layout->addLayout(row);
        actions->button(QDialogButtonBox::Ok)->setText("Use projectile");
        actions->button(QDialogButtonBox::Ok)->setEnabled(false);
    }
    layout->addWidget(actions);
    QObject::connect(actions,&QDialogButtonBox::rejected,&dialog,&QDialog::reject);
    QObject::connect(actions,&QDialogButtonBox::accepted,&dialog,&QDialog::accept);

    const auto select=[&](const QString &symbol,int z) {
        selected=symbol;
        if (!projectile) {
            dialog.accept();
            return;
        }
        isotope->clear();
        const auto element=symbol.toStdString();
        for (const auto &mass:ibeamcore::isotope_data(element))
            isotope->addItem(QString::number(mass.massNumber)+symbol,mass.massNumber);
        isotopeLabel->setText(symbol+" isotope");
        const auto preferred=isotope->findData(z==currentZ ? currentMass : preferredMass(element));
        isotope->setCurrentIndex(std::max(0,preferred));
        actions->button(QDialogButtonBox::Ok)->setEnabled(isotope->count()>0);
    };

    QPushButton *currentButton=nullptr;
    const QFontMetrics metrics(dialog.font());
    const int width=std::max(38,metrics.horizontalAdvance("Mg")+18);
    for (int period=0;period<9;++period) {
        const auto cells=QString::fromUtf8(periods[period]).split(' ');
        for (int column=0;column<cells.size();++column) {
            const auto &symbol=cells[column];
            const int row=period+(period>=7);
            if (symbol==".")
                continue;
            if (symbol.front().isDigit()) {
                auto *range=new QLabel(symbol);
                range->setAlignment(Qt::AlignCenter);
                range->setStyleSheet("font-size: 8pt;");
                grid->addWidget(range,row,column);
                continue;
            }
            auto *element=new QPushButton(symbol);
            const auto z=supportedAtomicNumber(symbol);
            element->setObjectName("element."+symbol);
            element->setProperty("periodicElement",true);
            element->setFixedSize(width,34);
            element->setAutoDefault(false);
            element->setCheckable(true);
            element->setEnabled(z>0 && !excluded.contains(symbol,Qt::CaseInsensitive));
            element->setToolTip(z>0 ? QString("%1 · Atomic number %2").arg(symbol).arg(z)
                                    : "Isotope data unavailable in iBeamSim");
            group->addButton(element);
            grid->addWidget(element,row,column);
            QObject::connect(element,&QPushButton::clicked,&dialog,[&,symbol,z]{select(symbol,z);});
            if (z>0 && z==currentZ) {
                element->setChecked(true);
                currentButton=element;
            }
        }
    }
    if (currentButton) {
        currentButton->setFocus();
        if (projectile)
            select(currentButton->text(),currentZ);
    }
    if (dialog.exec()!=QDialog::Accepted)
        return {};
    return projectile ? isotope->currentText() : selected;
}
}

QString chooseElement(QWidget *parent,const QString &current,const QStringList &excluded) {
    return pick(parent,current,false,excluded);
}
QString chooseProjectile(QWidget *parent,const QString &current) { return pick(parent,current,true); }
}
