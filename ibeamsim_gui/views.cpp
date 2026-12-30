#include "views.h"
#include <QMouseEvent>
#include <QContextMenuEvent>
#include <QHelpEvent>
#include <QMenu>
#include <QSettings>
#include <QPainter>
#include <QPainterPath>
#include <QRubberBand>
#include <QWheelEvent>
#include <QToolTip>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <ranges>

namespace ibeamsim_gui {
namespace {
QColor mix(const QColor &a,const QColor &b,double amount) {
    return QColor::fromRgbF(a.redF()*(1.-amount)+b.redF()*amount,
                            a.greenF()*(1.-amount)+b.greenF()*amount,
                            a.blueF()*(1.-amount)+b.blueF()*amount);
}
}
QColor layerColor(int index) {
    static const std::array colors{"#8798AE", "#AA91B7", "#C9A97D", "#929C78", "#BE8F88", "#9E9387"};
    return QColor(colors[static_cast<std::size_t>(index) % colors.size()]);
}

StackView::StackView(QWidget *parent) : QWidget(parent) {
    setMinimumSize(250,170);
    setCursor(Qt::PointingHandCursor);
    setAccessibleName("Sample cross-section from surface to depth");
    setToolTip("Click a layer to select it. Right-click for the depth profile.");
}

void StackView::setLayers(std::vector<ibeamcore::Layer> layers, bool foil) {
    layers_ = std::move(layers);
    foil_ = foil;
    update();
}

void StackView::select(int row) {
    selected_ = row;
    update();
}

void StackView::paintEvent(QPaintEvent *) {
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing);
    painter.fillRect(rect(),palette().alternateBase());
    const auto ink=palette().windowText().color();
    painter.setPen(ink);
    layerRects_.clear();
    if (layers_.empty()) {
        painter.drawText(rect(),Qt::AlignCenter,"Add a layer to build the cross-section");
        return;
    }

    constexpr double inset=14.;
    const QRectF strip(inset,40.,width()-2.*inset,height()-(foil_ ? 90. : 68.));
    const QRectF heading(inset,10.,strip.width(),20.);
    painter.drawText(heading,Qt::AlignLeft,"Surface");
    painter.drawText(heading,Qt::AlignRight,"Increasing depth →");

    // Reserve room for thin films and compress large areal thickness ratios.
    const auto count=static_cast<double>(layers_.size());
    const auto gap=std::min(4.,strip.width()/(3.*count));
    const auto usable=strip.width()-gap*(count-1.);
    const auto base=std::min(42.,usable/(2.*count));
    double total=0.;
    std::vector<double> weights;
    for (const auto &layer:layers_) {
        weights.push_back(1.+std::log1p(std::max(0.,layer.thickness)));
        total+=weights.back();
    }
    const auto spare=usable-base*count;
    const auto background=palette().alternateBase().color();
    double left=strip.left();
    for (int i=0;i<static_cast<int>(layers_.size());++i) {
        const auto color=layerColor(i);
        const auto span=base+spare*weights[i]/total;
        const QRectF cell(left,strip.top(),span,strip.height());
        layerRects_.push_back(cell);
        left+=span+gap;
        painter.setBrush(mix(background,color,i==selected_ ? .60 : .39));
        painter.setPen(QPen(i==selected_ ? ink : mix(background,color,.68),i==selected_ ? 1.7 : 1.));
        painter.drawRoundedRect(cell.adjusted(1.,1.,-1.,-1.),4.,4.);
        painter.setPen(ink);
        const auto label=span>=68. ? QString("Layer %1").arg(i+1) : QString::number(i+1);
        if (painter.fontMetrics().horizontalAdvance(label)+6. <= span)
            painter.drawText(cell,Qt::AlignCenter,label);
    }

    QString detail;
    if (selected_>=0 && selected_<static_cast<int>(layers_.size())) {
        const auto &layer=layers_[selected_];
        QStringList composition;
        for (const auto &species:layer.species)
            composition << QString::fromStdString(species.element)+" "+QString::number(100.*species.concentration,'g',4)+"%";
        detail=QString("Layer %1 · %2 · %3 × 10¹⁵ atoms/cm²")
            .arg(selected_+1).arg(composition.join(", "),QString::number(layer.thickness,'g',8));
    }
    painter.setPen(ink);
    painter.drawText(QRectF(inset,strip.bottom()+6.,strip.width(),20.),Qt::AlignLeft,
        painter.fontMetrics().elidedText(detail,Qt::ElideRight,static_cast<int>(strip.width())));
    if (foil_)
        painter.drawText(QRectF(inset,height()-22.,strip.width(),18.),Qt::AlignLeft,"Detector foil configured");
}

void StackView::mousePressEvent(QMouseEvent *event) {
    if (event->button()!=Qt::LeftButton || !picked)
        return;
    for (int i=0;i<static_cast<int>(layerRects_.size());++i) {
        if (layerRects_[i].contains(event->position())) {
            picked(i);
            return;
        }
    }
}
void StackView::contextMenuEvent(QContextMenuEvent *event) {
    if (!showDepthProfile)
        return;
    QMenu menu(this);
    menu.addAction("Show depth profile",this,[this]{showDepthProfile();});
    menu.exec(event->globalPos());
    event->accept();
}
SpectrumView::SpectrumView(QWidget *parent) : QWidget(parent) {
    isotopeEdges_=QSettings("iBeamLab","iBeamSim").value("view/isotopeEdges",false).toBool();
    setMinimumHeight(285);
    setAccessibleName("Spectrum plot");
    setToolTip("Scroll to zoom. Drag a rectangle to zoom both axes. Middle-drag to pan. Double-click to reset.");
    selection_ = new QRubberBand(QRubberBand::Rectangle,this);
}
void SpectrumView::setData(const Curves *curves, ibeamcore::Detector detector, bool lowerEdges) {
    curves_ = curves; detector_ = detector; lowerEdges_ = lowerEdges; update();
}
void SpectrumView::setFitScore(QString score) {
    if (fitScore_ == score)
        return;
    fitScore_ = std::move(score);
    update();
}
void SpectrumView::setDepthProfile(const std::vector<ibeamcore::Layer> &layers,
                                   std::vector<LayerIntervals> intervals) {
    if (!profile_) {
        profile_=true;
        setMinimumHeight(155);
        setAccessibleName("Sample depth profile");
    }
    profileDepths_.clear();
    profileIntervals_.clear();
    profileCurves_.clear();
    for (const auto &layer:layers)
        if (layer.thickness>0.)
            for (const auto &species:layer.species)
                profileCurves_.try_emplace(species.element);
    double depth=0.;
    for (std::size_t layerIndex=0;layerIndex<layers.size();++layerIndex) {
        const auto &layer=layers[layerIndex];
        if (layer.thickness<=0.)
            continue;
        if (!intervals.empty())
            profileIntervals_.push_back(layerIndex<intervals.size() ? std::move(intervals[layerIndex]) : LayerIntervals{});
        profileDepths_.push_back(depth);
        depth+=layer.thickness;
        profileDepths_.push_back(depth);
        for (auto &[element,curve]:profileCurves_) {
            const auto species=std::find_if(layer.species.begin(),layer.species.end(),[&](const auto &entry) {
                return entry.element==element;
            });
            const auto fraction=species==layer.species.end() ? 0. : species->concentration;
            curve.insert(curve.end(),2,fraction);
        }
    }
    curves_=&profileCurves_;
    update();
}
void SpectrumView::reset() {
    view_ = {0.,0.,1.,1.};
    fullExtent_ = {};
    selection_->hide();
    dragButton_ = Qt::NoButton;
    update();
}
void SpectrumView::setEnergyAxis(bool energy) {
    if (energy_ == energy)
        return;
    energy_ = energy;
    reset();
}
void SpectrumView::setSmoothing(int radius) { radius_ = radius; update(); }
void SpectrumView::setElements(bool visible) { elements_ = visible; update(); }
void SpectrumView::setElementVisible(const std::string &name, bool visible) {
    if (visible)
        hiddenElements_.erase(name);
    else
        hiddenElements_.insert(name);
    update();
}

void SpectrumView::setSurfaceEdges(std::vector<ibeamsim::SurfaceEdge> edges) {
    std::sort(edges.begin(),edges.end(),[](const auto &a,const auto &b) { return a.energyKeV<b.energyKeV; });
    surfaceEdges_=std::move(edges);
    update();
}

void SpectrumView::paintEvent(QPaintEvent *) {
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing);
    painter.fillRect(rect(), palette().base());
    plotArea_ = {};
    renderedTraces_.clear();
    const auto textHeight=painter.fontMetrics().height();
    const auto profileLeft=painter.fontMetrics().horizontalAdvance("1e−09")+21;
    QRectF plot=profile_ ? rect().adjusted(profileLeft,7,-10,-2*textHeight-5) :
                           rect().adjusted(75,38,-24,-45);
    if (plot.width() <= 0 || plot.height() <= 0)
        return;
    constexpr std::string_view suffix = "-Contribution";
    struct Trace {
        const ibeamcore::Counts *counts;
        QString label;
        QPen pen;
    };
    std::vector<Trace> traces;
    if (curves_) {
        const bool dark = palette().base().color().lightness() < 128;
        static constexpr std::array lightTraces{"#0057A3","#08734A","#9A2A8D","#006A77",
                                                "#AB2138","#694700","#5735A2","#386000"};
        static constexpr std::array darkTraces{"#64B5FF","#62DC9D","#F194E1","#53D6E4",
                                               "#FF8496","#F5DD69","#BBA6FF","#B6DA56"};
        const auto &elementColors=dark ? darkTraces : lightTraces;
        auto primary = [&](const char *name, const QColor &color, double weight) {
            if (const auto it = curves_->find(name); it != curves_->end() && !it->second.empty())
                traces.push_back({&it->second, QString::fromLatin1(name), QPen(color,weight)});
        };
        primary("Experimental", palette().text().color(), 1.6);
        primary("Simulated", QColor(dark ? "#FFAA50" : "#B44800"), 2.0);
        std::size_t colored = 0;
        for (const auto &[name, counts] : *curves_) {
            if (name == "Experimental" || name == "Simulated")
                continue;
            const QColor color(elementColors[colored++ % elementColors.size()]);
            const bool elemental = name.ends_with(suffix);
            if (counts.empty() || (elemental && (!elements_ || hiddenElements_.contains(name))))
                continue;
            const auto label = elemental ? name.substr(0,name.size()-suffix.size()) : name;
            traces.push_back({&counts,QString::fromStdString(label),QPen(color,1.45)});
        }
    }

    const auto rowHeight=static_cast<double>(textHeight+(profile_ ? 2 : 4));
    double keyX=plot.left(), keyY=(profile_ ? 2. : 8.)+rowHeight/2.;
    double keyRight=plot.right();
    if (!profile_ && !fitScore_.isEmpty()) {
        const auto score=painter.fontMetrics().elidedText(fitScore_,Qt::ElideRight,
                                                        static_cast<int>(plot.width()/2.));
        const auto width=painter.fontMetrics().horizontalAdvance(score);
        painter.setPen(palette().text().color());
        painter.drawText(QRectF(plot.right()-width,8.,width,rowHeight),Qt::AlignRight | Qt::AlignVCenter,score);
        keyRight-=width+12.;
    }
    for (const auto &trace : traces) {
        const auto label = painter.fontMetrics().elidedText(trace.label,Qt::ElideRight,
            std::max(0,static_cast<int>(plot.width())-32));
        if ((keyX > plot.left() || keyRight < plot.right()) &&
            keyX + painter.fontMetrics().horizontalAdvance(label) + 32 > keyRight) {
            keyX = plot.left();
            keyY += rowHeight;
            keyRight = plot.right();
        }
        const auto width = painter.fontMetrics().horizontalAdvance(label) + 32;
        painter.setPen(QPen(trace.pen.color(),3.));
        painter.drawLine(QPointF(keyX,keyY),QPointF(keyX+14,keyY));
        painter.setPen(palette().text().color());
        painter.drawText(QRectF(keyX+19,keyY-rowHeight/2.,width-19.,rowHeight),
                         Qt::AlignLeft | Qt::AlignVCenter,label);
        keyX += width;
    }
    if (!traces.empty())
        plot.setTop(std::max(plot.top(),keyY+rowHeight/2.+(profile_ ? 3. : 7.)));
    if (plot.height() <= 0)
        return;
    plotArea_ = plot;
    std::size_t length = 0;
    for (const auto &trace : traces)
        length = std::max(length,trace.counts->size());
    const double minDepth=profileDepths_.size()>1
        ? std::max(std::numeric_limits<double>::denorm_min(),profileDepths_[1]/10.) : .1;
    auto linearX = [&](double channel) {
        if (profile_)
            return profileDepths_.empty() ? channel : profileDepths_[static_cast<std::size_t>(channel)];
        if (!energy_)
            return channel;
        auto energy = [&](double c) {
            return detector_.calibrationOffset + c * (detector_.calibrationLinear + c * detector_.calibrationQuadratic);
        };
        return lowerEdges_ ? (energy(channel)+energy(channel+1.))*.5 : energy(channel);
    };
    // On an energy axis, stay within the increasing portion of the
    // calibration. A pileup tail can extend past a quadratic turning point.
    if (!profile_ && energy_ && detector_.calibrationQuadratic<0.)
        while (length>1 && linearX(length-1)<=linearX(length-2))
            --length;
    auto minimumX=minDepth;
    if (logX_ && !profile_) {
        minimumX=.1;
        for (std::size_t i=0;i<length;++i) {
            const auto coordinate=linearX(i);
            if (coordinate>0.) {
                minimumX=std::max(std::numeric_limits<double>::denorm_min(),coordinate/10.);
                break;
            }
        }
    }
    const auto x=[&](double channel) {
        const auto coordinate=linearX(channel);
        return logX_ ? std::log10(std::max(coordinate,minimumX)) : coordinate;
    };
    double largest=0., smallest=std::numeric_limits<double>::infinity();
    for (const auto &trace:traces)
        for (const auto value:std::span(*trace.counts).first(std::min(length,trace.counts->size()))) {
            largest=std::max(largest,value);
            if (value>0.)
                smallest=std::min(smallest,value);
        }
    const auto extent = static_cast<double>(length > 1 ? length-1 : length == 1 ? 1 : 1000);
    const double origin = x(0.);
    const double xSpan = std::max(1e-9, x(extent)-origin);
    const double fullYMin = log_ && std::isfinite(smallest)
        ? (profile_ ? std::min(-1.,std::floor(std::log10(smallest))) :
           std::floor(std::log10(smallest / (2.*radius_+1.)))) : 0.;
    const double fullYMax = log_ && largest > 0.
        ? std::max(fullYMin+1., std::ceil(std::log10(largest))) :
          (profile_ ? 1. : largest > 0. ? largest*1.06 : 1.);
    const double ySpan = fullYMax-fullYMin;
    const QRectF extentNow(origin,-fullYMax,xSpan,ySpan);
    if (fullExtent_.isValid() && fullExtent_!=extentNow) {
        // A newly calculated trace can have a different peak or channel
        // count. Preserve an explicitly zoomed range in plot coordinates.
        const auto preserve=[](double offset,double width,double oldStart,double oldSpan,
                               double newStart,double newSpan) {
            if (width==1.)
                return std::pair{0.,1.};
            const auto nextWidth=std::clamp(width*oldSpan/newSpan,.00001,1.);
            const auto nextOffset=(oldStart+offset*oldSpan-newStart)/newSpan;
            return std::pair{std::clamp(nextOffset,0.,1.-nextWidth),nextWidth};
        };
        const auto [left,width]=preserve(view_.left(),view_.width(),fullExtent_.left(),
            fullExtent_.width(),extentNow.left(),extentNow.width());
        const auto [top,height]=preserve(view_.top(),view_.height(),fullExtent_.top(),
            fullExtent_.height(),extentNow.top(),extentNow.height());
        view_={left,top,width,height};
    }
    fullExtent_=extentNow;
    const double xmin = origin+xSpan*view_.left(), xmax = origin+xSpan*view_.right();
    const double ymin = fullYMax-ySpan*view_.bottom(), ymax = fullYMax-ySpan*view_.top();
    for (int i = 0; i <= 5; ++i) {
        const auto fraction = i / 5.;
        const double px = plot.left() + fraction * plot.width();
        const double py = plot.bottom() - fraction * plot.height();
        painter.setPen(mix(palette().base().color(),palette().mid().color(),.35));
        painter.drawLine(QPointF(px,plot.top()), QPointF(px,plot.bottom()));
        painter.drawLine(QPointF(plot.left(),py), QPointF(plot.right(),py));
        painter.setPen(palette().text().color());
        const auto scaleX=xmin+(xmax-xmin)*fraction;
        const auto xLabel=QString::number(logX_ ? std::pow(10.,scaleX) : scaleX,'g',5);
        const auto labelWidth=painter.fontMetrics().horizontalAdvance(xLabel)+2.;
        const auto labelLeft=std::clamp(px-labelWidth/2.,1.,std::max(1.,width()-labelWidth-1.));
        painter.drawText(QRectF(labelLeft,plot.bottom()+(profile_ ? 2 : 6),labelWidth,textHeight),
                         Qt::AlignCenter,xLabel);
        const auto scaleValue=ymin+(ymax-ymin)*fraction;
        const double tickLeft=profile_ ? 17. : 13.;
        painter.drawText(QRectF(tickLeft,py-textHeight/2.,plot.left()-tickLeft-5.,textHeight),
                         Qt::AlignRight | Qt::AlignVCenter,
                         QString::number(log_ ? std::pow(10.,scaleValue) : scaleValue,'g',4));
    }
    painter.setPen(palette().mid().color());
    painter.drawLine(plot.bottomLeft(),plot.bottomRight());
    painter.drawLine(plot.bottomLeft(),plot.topLeft());
    painter.setPen(palette().text().color());
    painter.drawText(QRectF(plot.left(),height()-(profile_ ? textHeight+1 : 22),plot.width(),textHeight),
                     Qt::AlignCenter,
                     profile_ ? "Areal depth (10¹⁵ atoms/cm²)" : energy_ ? "Detected energy (keV)" : "Channel");
    painter.save();
    painter.translate(profile_ ? textHeight/2.+1. : 14.,plot.center().y());
    painter.rotate(-90);
    painter.drawText(QRectF(-plot.height()/2,-11,plot.height(),18), Qt::AlignCenter,
                     profile_ ? "Atomic fraction" : "Counts per channel");
    painter.restore();

    if (!profile_ && !surfaceEdges_.empty()) {
        painter.save();
        painter.setClipRect(plot);
        const double quadratic=detector_.calibrationQuadratic;
        const double offset=detector_.calibrationOffset +
            (lowerEdges_ ? .5*(detector_.calibrationLinear+quadratic) : 0.);
        const double slope=detector_.calibrationLinear+(lowerEdges_ ? quadratic : 0.);
        const auto color=palette().text().color();
        QColor lineColor=color;
        lineColor.setAlpha(145);
        std::array<double,4> rowEnd;
        rowEnd.fill(plot.left());
        for (const auto &marker:surfaceEdges_) {
            if (!isotopeEdges_ && !marker.showForElement)
                continue;
            double coordinate=marker.energyKeV;
            if (!energy_) {
                const double change=marker.energyKeV-offset;
                const double discriminant=slope*slope+4.*quadratic*change;
                if (discriminant<0.)
                    continue;
                const double denominator=slope+std::sqrt(discriminant);
                if (!(denominator>0.))
                    continue;
                coordinate=2.*change/denominator;
            }
            if (logX_) {
                if (coordinate<=0.)
                    continue;
                coordinate=std::log10(std::max(coordinate,minimumX));
            }
            if (coordinate<xmin || coordinate>xmax)
                continue;
            const double px=plot.left()+(coordinate-xmin)/(xmax-xmin)*plot.width();
            painter.setPen(QPen(lineColor,1.,Qt::DashLine));
            painter.drawLine(QPointF(px,plot.top()),QPointF(px,plot.bottom()));
            auto label=QString::fromStdString(marker.label);
            if (isotopeEdges_ && marker.massNumber>0) {
                const auto digits=QStringLiteral("\u2070\u00B9\u00B2\u00B3\u2074\u2075\u2076\u2077\u2078\u2079");
                QString mass;
                for (const auto digit:QString::number(marker.massNumber))
                    mass+=digits[digit.digitValue()];
                label.prepend(mass);
            }
            const double width=painter.fontMetrics().horizontalAdvance(label)+6.;
            if (width>=plot.width())
                continue;
            const double left=std::clamp(px+3.,plot.left(),plot.right()-width);
            for (std::size_t row=0; row<rowEnd.size(); ++row) {
                if (left<rowEnd[row])
                    continue;
                const QRectF box(left,plot.top()+3.+row*rowHeight,width,rowHeight);
                painter.fillRect(box,palette().base());
                painter.setPen(color);
                painter.drawText(box,Qt::AlignCenter,label);
                rowEnd[row]=box.right()+3.;
                break;
            }
        }
        painter.restore();
    }

    if (!length) {
        painter.drawText(plot,Qt::AlignCenter,
                         profile_ ? "Add a layer to show its depth profile" : "Run a simulation or open a measured spectrum");
        return;
    }
    for (const auto &trace : traces) {
        const auto &curve = *trace.counts;
        painter.setPen(trace.pen);
        painter.save();
        painter.setClipRect(plot);
        QPainterPath line;
        bool start = true;
        const auto visibleLength=std::min(curve.size(),length);
        const auto channels = std::views::iota(std::size_t{0},visibleLength);
        const auto coordinate = [&](std::size_t channel) { return x(static_cast<double>(channel)); };
        const auto startChannel = static_cast<std::size_t>(
            std::ranges::lower_bound(channels,xmin,{},coordinate)-channels.begin());
        const auto endChannel = static_cast<std::size_t>(
            std::ranges::upper_bound(channels,xmax,{},coordinate)-channels.begin());
        const auto lo = startChannel > 0 ? startChannel-1 : 0;
        const auto hi = std::min(visibleLength,endChannel+1);
        for (std::size_t i = lo; i < hi; ++i) {
            double count = curve[i];
            if (radius_ > 0) {
                const auto radius = static_cast<std::size_t>(radius_);
                const auto a = i > radius ? i-radius : 0;
                const auto b = std::min(curve.size(),i+radius+1);
                count = 0.;
                for (auto j = a; j < b; ++j)
                    count += curve[j];
                count /= static_cast<double>(b-a);
            }
            if (log_ && count <= 0.) {
                start = true;
                continue;
            }
            const auto value = log_ ? std::log10(count) : count;
            const QPointF point(plot.left()+(x(static_cast<double>(i))-xmin)/(xmax-xmin)*plot.width(),
                                plot.bottom()-(value-ymin)/(ymax-ymin)*plot.height());
            if (start)
                line.moveTo(point);
            else
                line.lineTo(point);
            if (curve.size() == 1)
                painter.drawEllipse(point,2.,2.);
            start = false;
        }
        if (!profileIntervals_.empty()) {
            auto fill=trace.pen.color();
            fill.setAlpha(55);
            const auto symbol=trace.label.toStdString();
            for (std::size_t i=0;i<profileIntervals_.size();++i) {
                const auto &layerIntervals=profileIntervals_[i];
                const auto found=layerIntervals.find(symbol);
                if (found==layerIntervals.end())
                    continue;
                const auto left=std::max(x(2*i),xmin), right=std::min(x(2*i+1),xmax);
                if (left>=right)
                    continue;
                const auto [low,high]=found->second;
                if (log_ && high<=0.)
                    continue;
                const auto toY=[&](double value) {
                    if (log_)
                        value=value>0. ? std::log10(value) : fullYMin;
                    return plot.bottom()-(value-ymin)/(ymax-ymin)*plot.height();
                };
                const auto toX=[&](double value) {
                    return plot.left()+(value-xmin)/(xmax-xmin)*plot.width();
                };
                painter.fillRect(QRectF(QPointF(toX(left),toY(high)),
                                        QPointF(toX(right),toY(low))),fill);
            }
        }
        painter.drawPath(line);
        if (!profile_)
            renderedTraces_.emplace_back(trace.label,std::move(line));
        painter.restore();
    }
}
bool SpectrumView::event(QEvent *event) {
    if (event->type()!=QEvent::ToolTip || profile_)
        return QWidget::event(event);
    auto *help=static_cast<QHelpEvent *>(event);
    const QPointF cursor=help->pos();
    if (!plotArea_.contains(cursor))
        return QWidget::event(event);
    constexpr double radius=7.;
    double best=radius*radius;
    QString label;
    const auto squared=[](QPointF p){return QPointF::dotProduct(p,p);};
    for (const auto &[name,path]:renderedTraces_) {
        const auto indices=std::views::iota(0,path.elementCount());
        const auto first=std::ranges::lower_bound(indices,cursor.x()-radius,{},
            [&](int i){return path.elementAt(i).x;});
        for (auto index=first;index!=indices.end();++index) {
            const auto end=path.elementAt(*index);
            const QPointF point(end.x,end.y);
            auto distance=squared(cursor-point);
            if (*index>0 && end.isLineTo()) {
                const auto before=path.elementAt(*index-1);
                const QPointF start(before.x,before.y);
                const auto segment=point-start;
                const double length=squared(segment);
                if (length>0.) {
                    const auto t=std::clamp(QPointF::dotProduct(cursor-start,segment)/length,0.,1.);
                    distance=squared(cursor-(start+t*segment));
                }
            }
            if (distance<best) {
                best=distance;
                label=name;
            }
            if (end.x>cursor.x()+radius)
                break;
        }
    }
    if (label.isEmpty()) {
        QToolTip::hideText();
        event->ignore();
    } else {
        QToolTip::showText(help->globalPos(),"<qt>"+label.toHtmlEscaped()+"</qt>",this,
                           QRect(help->pos()-QPoint(6,6),QSize(13,13)));
    }
    return true;
}
void SpectrumView::wheelEvent(QWheelEvent *event) {
    if (!plotArea_.contains(event->position()) || dragButton_ != Qt::NoButton) {
        event->ignore();
        return;
    }
    // Precision touchpads can report pixel deltas, while mouse wheels report eighths of a degree.
    const double steps = event->pixelDelta().y() != 0 ? event->pixelDelta().y()/48.
                                                     : event->angleDelta().y()/120.;
    if (steps == 0.) {
        event->accept();
        return;
    }
    const auto offset = event->position()-plotArea_.topLeft();
    const auto x = offset.x()/plotArea_.width(), y = offset.y()/plotArea_.height();
    const auto factor = std::pow(1.2,-steps);
    const auto width = std::clamp(view_.width()*factor,.00001,1.);
    const auto height = std::clamp(view_.height()*factor,.00001,1.);
    view_ = {
        std::clamp(view_.left()+x*(view_.width()-width),0.,1.-width),
        std::clamp(view_.top()+y*(view_.height()-height),0.,1.-height),
        width,height
    };
    update();
    event->accept();
}
void SpectrumView::mousePressEvent(QMouseEvent *event) {
    if (!plotArea_.contains(event->position()) ||
        (event->button() != Qt::LeftButton && event->button() != Qt::MiddleButton))
        return;
    dragButton_ = event->button();
    last_ = anchor_ = event->position();
    if (dragButton_ == Qt::LeftButton) {
        selection_->setGeometry(QRectF(anchor_,QSizeF{}).toRect());
        selection_->show();
    }
}
void SpectrumView::mouseMoveEvent(QMouseEvent *event) {
    if (dragButton_ == Qt::LeftButton) {
        const auto box = QRectF(anchor_,event->position()).normalized().intersected(plotArea_);
        selection_->setGeometry(box.toAlignedRect());
        return;
    }
    if (dragButton_ != Qt::MiddleButton || plotArea_.isEmpty())
        return;
    const auto delta = event->position()-last_;
    view_.moveTopLeft({
        std::clamp(view_.left()-delta.x()*view_.width()/plotArea_.width(),0.,1.-view_.width()),
        std::clamp(view_.top()-delta.y()*view_.height()/plotArea_.height(),0.,1.-view_.height())
    });
    last_ = event->position();
    update();
}
void SpectrumView::mouseReleaseEvent(QMouseEvent *event) {
    if (event->button() != dragButton_)
        return;
    dragButton_ = Qt::NoButton;
    selection_->hide();
    if (event->button() != Qt::LeftButton)
        return;
    const auto box = QRectF(anchor_,event->position()).normalized().intersected(plotArea_);
    if (box.width() < 5. || box.height() < 5.)
        return;
    const auto w = view_.width()/plotArea_.width(), h = view_.height()/plotArea_.height();
    if (box.width()*w < .00001 || box.height()*h < .00001)
        return;
    view_ = {view_.left()+(box.left()-plotArea_.left())*w,
             view_.top()+(box.top()-plotArea_.top())*h,box.width()*w,box.height()*h};
    update();
}
void SpectrumView::mouseDoubleClickEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton && plotArea_.contains(event->position()))
        reset();
}
void SpectrumView::contextMenuEvent(QContextMenuEvent *event) {
    QMenu menu(this);
    auto *logY=menu.addAction("Log Y",this,[this]{log_=!log_;reset();});
    logY->setCheckable(true);
    logY->setChecked(log_);
    auto *logX=menu.addAction("Log X",this,[this]{logX_=!logX_;reset();});
    logX->setCheckable(true);
    logX->setChecked(logX_);
    menu.addAction("Reset zoom",this,&SpectrumView::reset);
    if (!profile_) {
        auto *isotopes=menu.addAction("Isotope edge labels");
        isotopes->setCheckable(true);
        isotopes->setChecked(isotopeEdges_);
        connect(isotopes,&QAction::toggled,this,[this](bool show) {
            isotopeEdges_=show;
            QSettings("iBeamLab","iBeamSim").setValue("view/isotopeEdges",show);
            update();
        });
    }
    if (showSchematic)
        menu.addAction("Show schematic",this,[this]{showSchematic();});
    menu.exec(event->globalPos());
    event->accept();
}
}






