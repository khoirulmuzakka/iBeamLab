#pragma once
#include "project.h"
#include <QColor>
#include <QPainterPath>
#include <QRectF>
#include <QWidget>
#include <functional>
#include <set>

class QRubberBand;
class QContextMenuEvent;

namespace ibeamsim_gui {
QColor layerColor(int index);

class StackView final : public QWidget {
public:
    explicit StackView(QWidget *parent = nullptr);
    void setLayers(std::vector<ibeamcore::Layer> layers, bool foil);
    void select(int row);
    std::function<void(int)> picked;
    std::function<void()> showDepthProfile;
protected:
    void paintEvent(QPaintEvent *) override;
    void mousePressEvent(QMouseEvent *) override;
    void contextMenuEvent(QContextMenuEvent *) override;
private:
    std::vector<ibeamcore::Layer> layers_;
    std::vector<QRectF> layerRects_;
    int selected_ = -1;
    bool foil_ = false;
};

class SpectrumView final : public QWidget {
public:
    using LayerIntervals=std::map<std::string,std::pair<double,double>>;
    explicit SpectrumView(QWidget *parent = nullptr);
    void setData(const Curves *, ibeamcore::Detector, bool lowerEdges);
    void setFitScore(QString score);
    void setDepthProfile(const std::vector<ibeamcore::Layer> &, std::vector<LayerIntervals> intervals = {});
    void reset();
    void setEnergyAxis(bool energy);
    void setSmoothing(int radius);
    void setSurfaceEdges(std::vector<ibeamsim::SurfaceEdge>);
    void setElements(bool visible);
    void setElementVisible(const std::string &, bool visible);
    std::function<void()> showSchematic;
protected:
    bool event(QEvent *) override;
    void paintEvent(QPaintEvent *) override;
    void wheelEvent(QWheelEvent *) override;
    void mousePressEvent(QMouseEvent *) override;
    void mouseMoveEvent(QMouseEvent *) override;
    void mouseReleaseEvent(QMouseEvent *) override;
    void mouseDoubleClickEvent(QMouseEvent *) override;
    void contextMenuEvent(QContextMenuEvent *) override;
private:
    const Curves *curves_ = nullptr;
    Curves profileCurves_;
    QString fitScore_;
    std::vector<ibeamsim::SurfaceEdge> surfaceEdges_;
    bool isotopeEdges_ = false;
    std::vector<double> profileDepths_;
    std::vector<LayerIntervals> profileIntervals_;
    std::set<std::string> hiddenElements_;
    ibeamcore::Detector detector_;
    bool lowerEdges_ = false, energy_ = false, log_ = false, elements_ = false, profile_ = false;
    bool logX_ = false;
    std::vector<std::pair<QString,QPainterPath>> renderedTraces_;
    int radius_ = 0;
    QRectF plotArea_;
    QRectF fullExtent_; // Data coordinates, with the vertical coordinate increasing downwards.
    QRectF view_{0.,0.,1.,1.}; // Fractions of the full plot, from its top-left corner.
    QRubberBand *selection_ = nullptr;
    Qt::MouseButton dragButton_ = Qt::NoButton;
    QPointF anchor_, last_;
};
}


