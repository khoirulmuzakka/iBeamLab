#pragma once

#include <QStringList>
#include <ibeamcore/sample.h>
#include <memory>
#include <vector>

class QWidget;

namespace ibeamsim_gui {
struct Project;
struct UncertaintyReport {
    QString summary;
    QStringList names, warnings;
    double confidence=.90;
    std::vector<ibeamcore::Layer> sampleLayers;
    std::vector<double> estimate, deviation, lower, upper;
    std::vector<std::vector<double>> covariance, correlation;
};

void saveUncertaintyReport(Project &,const UncertaintyReport &);
std::shared_ptr<UncertaintyReport> readUncertaintyReport(const Project &);
void showUncertaintyReport(QWidget *parent,const UncertaintyReport &);
}
