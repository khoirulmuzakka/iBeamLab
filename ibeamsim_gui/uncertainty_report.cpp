#include "uncertainty_report.h"

#include "project.h"
#include <QDataStream>
#include <QDialog>
#include <QDialogButtonBox>
#include <QFileDialog>
#include <QHeaderView>
#include <QLabel>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSaveFile>
#include <QTableWidget>
#include <QTabWidget>
#include <QVBoxLayout>
#include <QVariant>
#include <QXmlStreamWriter>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ibeamsim_gui {
namespace {
using Rows=QList<QList<QVariant>>;
struct Sheet {
    QString name;
    Rows rows;
};

constexpr auto spreadsheet="http://schemas.openxmlformats.org/spreadsheetml/2006/main";
constexpr auto officeRelations="http://schemas.openxmlformats.org/officeDocument/2006/relationships";
constexpr auto packageRelations="http://schemas.openxmlformats.org/package/2006/relationships";

QByteArray xml(auto write) {
    QByteArray bytes;
    QXmlStreamWriter stream(&bytes);
    stream.writeStartDocument();
    write(stream);
    stream.writeEndDocument();
    return bytes;
}

QByteArray worksheet(const Rows &rows) {
    return xml([&](auto &w) {
        w.writeStartElement("worksheet");
        w.writeDefaultNamespace(spreadsheet);
        w.writeStartElement("sheetData");
        for (const auto &row:rows) {
            w.writeStartElement("row");
            for (const auto &cell:row) {
                w.writeStartElement("c");
                if (cell.typeId()==QMetaType::Double) {
                    const auto value=cell.toDouble();
                    if (std::isfinite(value))
                        w.writeTextElement("v",QString::number(value,'g',17));
                } else {
                    w.writeAttribute("t","inlineStr");
                    w.writeStartElement("is");
                    w.writeTextElement("t",cell.toString());
                    w.writeEndElement();
                }
                w.writeEndElement();
            }
            w.writeEndElement();
        }
        w.writeEndElement();
        w.writeEndElement();
    });
}

quint32 crc32(const QByteArray &bytes) {
    quint32 crc=0xffffffff;
    for (const unsigned char byte:bytes) {
        crc^=byte;
        for (int bit=0;bit<8;++bit)
            crc=(crc>>1) ^ ((crc&1) ? 0xedb88320u : 0u);
    }
    return ~crc;
}

// XLSX uses a ZIP container. These small report sheets use stored ZIP entries.
void writeWorkbook(const QString &path,const std::vector<Sheet> &sheets) {
    using Entry=std::pair<QByteArray,QByteArray>;
    std::vector<Entry> files;
    files.emplace_back("[Content_Types].xml",xml([&](auto &w) {
        w.writeStartElement("Types");
        w.writeDefaultNamespace("http://schemas.openxmlformats.org/package/2006/content-types");
        for (const auto &[ext,type]:{Entry{"rels","application/vnd.openxmlformats-package.relationships+xml"},
                                     Entry{"xml","application/xml"}}) {
            w.writeEmptyElement("Default");
            w.writeAttribute("Extension",QString::fromLatin1(ext));
            w.writeAttribute("ContentType",QString::fromLatin1(type));
        }
        w.writeEmptyElement("Override");
        w.writeAttribute("PartName","/xl/workbook.xml");
        w.writeAttribute("ContentType","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml");
        for (std::size_t i=0;i<sheets.size();++i) {
            w.writeEmptyElement("Override");
            w.writeAttribute("PartName",QString("/xl/worksheets/sheet%1.xml").arg(i+1));
            w.writeAttribute("ContentType","application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml");
        }
        w.writeEndElement();
    }));
    const auto relationship=[](auto &w,std::size_t i,const QString &type,const QString &target) {
        w.writeEmptyElement("Relationship");
        w.writeAttribute("Id",QString("rId%1").arg(i+1));
        w.writeAttribute("Type",QString(officeRelations)+"/"+type);
        w.writeAttribute("Target",target);
    };
    files.emplace_back("_rels/.rels",xml([&](auto &w) {
        w.writeStartElement("Relationships");
        w.writeDefaultNamespace(packageRelations);
        relationship(w,0,"officeDocument","xl/workbook.xml");
        w.writeEndElement();
    }));
    files.emplace_back("xl/workbook.xml",xml([&](auto &w) {
        w.writeStartElement("workbook");
        w.writeDefaultNamespace(spreadsheet);
        w.writeNamespace(officeRelations,"r");
        w.writeStartElement("sheets");
        for (std::size_t i=0;i<sheets.size();++i) {
            w.writeEmptyElement("sheet");
            w.writeAttribute("name",sheets[i].name);
            w.writeAttribute("sheetId",QString::number(i+1));
            w.writeAttribute(officeRelations,"id",QString("rId%1").arg(i+1));
        }
        w.writeEndElement();
        w.writeEndElement();
    }));
    files.emplace_back("xl/_rels/workbook.xml.rels",xml([&](auto &w) {
        w.writeStartElement("Relationships");
        w.writeDefaultNamespace(packageRelations);
        for (std::size_t i=0;i<sheets.size();++i)
            relationship(w,i,"worksheet",QString("worksheets/sheet%1.xml").arg(i+1));
        w.writeEndElement();
    }));
    for (std::size_t i=0;i<sheets.size();++i)
        files.emplace_back(QString("xl/worksheets/sheet%1.xml").arg(i+1).toUtf8(),worksheet(sheets[i].rows));

    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly))
        throw std::runtime_error(file.errorString().toStdString());
    QDataStream out(&file);
    out.setByteOrder(QDataStream::LittleEndian);
    QByteArray directory;
    QDataStream index(&directory,QIODevice::WriteOnly);
    index.setByteOrder(QDataStream::LittleEndian);
    constexpr quint16 zero=0, version=20, dosDate=33; // 1980-01-01
    for (const auto &[name,contents]:files) {
        const auto offset=static_cast<quint32>(file.pos());
        const auto size=static_cast<quint32>(contents.size());
        const auto crc=crc32(contents);
        const auto length=static_cast<quint16>(name.size());
        out << quint32{0x04034b50} << version << zero << zero << zero << dosDate
            << crc << size << size << length << zero;
        out.writeRawData(name.constData(),name.size());
        out.writeRawData(contents.constData(),contents.size());
        index << quint32{0x02014b50} << version << version << zero << zero << zero << dosDate
              << crc << size << size << length << zero << zero << zero << zero << quint32{0} << offset;
        index.writeRawData(name.constData(),name.size());
    }
    const auto offset=static_cast<quint32>(file.pos());
    out.writeRawData(directory.constData(),directory.size());
    const auto count=static_cast<quint16>(files.size());
    out << quint32{0x06054b50} << zero << zero << count << count
        << static_cast<quint32>(directory.size()) << offset << zero;
    if (out.status()!=QDataStream::Ok || !file.commit())
        throw std::runtime_error("Could not save the XLSX workbook.");
}

Rows matrixRows(const QStringList &names,const std::vector<std::vector<double>> &matrix) {
    Rows rows{{"Parameter"}};
    for (const auto &name:names)
        rows.front().append(name);
    for (qsizetype i=0;i<names.size();++i) {
        QList<QVariant> row{names[i]};
        for (qsizetype j=0;j<names.size();++j)
            row.append(matrix.empty() ? std::numeric_limits<double>::quiet_NaN() : matrix[i][j]);
        rows.append(std::move(row));
    }
    return rows;
}

QTableWidget *reportTable(const Rows &rows) {
    auto *table=new QTableWidget(rows.size()-1,rows.front().size()-1);
    QStringList headers;
    for (qsizetype j=1;j<rows.front().size();++j)
        headers << rows.front()[j].toString();
    table->setHorizontalHeaderLabels(headers);
    QStringList names;
    for (qsizetype i=1;i<rows.size();++i) {
        names << rows[i].front().toString();
        for (qsizetype j=1;j<rows[i].size();++j) {
            const auto v=rows[i][j].toDouble();
            auto *cell=new QTableWidgetItem(std::isfinite(v) ? QString::number(v,'g',11) : "—");
            cell->setTextAlignment(Qt::AlignRight|Qt::AlignVCenter);
            table->setItem(i-1,j-1,cell);
        }
    }
    table->setVerticalHeaderLabels(names);
    table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
    table->setAlternatingRowColors(true);
    return table;
}
}

void saveUncertaintyReport(Project &project,const UncertaintyReport &report) {
    toml::table result{{"summary",report.summary.toStdString()},{"confidence_level",report.confidence}};
    toml::array sample;
    for (const auto &layer:report.sampleLayers)
        sample.push_back(encodeLayer(layer));
    result.insert("layers",std::move(sample));
    toml::array warnings;
    for (const auto &warning:report.warnings)
        warnings.push_back(warning.toStdString());
    result.insert("warnings",std::move(warnings));
    toml::array parameters;
    for (qsizetype i=0;i<report.names.size();++i) {
        toml::table entry{{"name",report.names[i].toStdString()},{"estimate",report.estimate[i]}};
        const auto add=[&](const char *key,double value) {
            if (std::isfinite(value))
                entry.insert(key,value);
        };
        add("standard_deviation",report.deviation[i]);
        add("lower",report.lower[i]);
        add("upper",report.upper[i]);
        parameters.push_back(std::move(entry));
    }
    result.insert("parameters",std::move(parameters));
    if (!report.covariance.empty()) {
        toml::array covariance;
        for (const auto &values:report.covariance) {
            toml::array row;
            for (const auto value:values)
                row.push_back(value);
            covariance.push_back(std::move(row));
        }
        result.insert("covariance",std::move(covariance));
    }
    project.section({"fitting","uncertainty"}).insert_or_assign("result",std::move(result));
}

std::shared_ptr<UncertaintyReport> readUncertaintyReport(const Project &project) {
    const auto &result=project.section({"fitting","uncertainty","result"});
    const auto *parameters=result["parameters"].as_array();
    if (!parameters || parameters->empty())
        return {};
    constexpr auto missing=std::numeric_limits<double>::quiet_NaN();
    auto report=std::make_shared<UncertaintyReport>();
    report->summary=QString::fromStdString(result["summary"].value_or(std::string("Uncertainty analysis")));
    report->confidence=result["confidence_level"].value_or(.90);
    if (!(report->confidence>0 && report->confidence<1))
        return {};
    try {
        report->sampleLayers=readLayers(result);
    } catch (const std::exception &) {
        return {};
    }
    if (const auto *warnings=result["warnings"].as_array())
        for (const auto &entry:*warnings)
            if (const auto message=entry.value<std::string>())
                report->warnings << QString::fromStdString(*message);
    for (const auto &entry:*parameters) {
        const auto fields=toml::node_view{entry};
        const auto name=fields["name"].value<std::string>();
        const auto estimate=fields["estimate"].value<double>();
        if (!name || !estimate || !std::isfinite(*estimate))
            return {};
        report->names << QString::fromStdString(*name);
        report->estimate.push_back(*estimate);
        report->deviation.push_back(fields["standard_deviation"].value_or(missing));
        report->lower.push_back(fields["lower"].value_or(missing));
        report->upper.push_back(fields["upper"].value_or(missing));
    }
    if (const auto *matrix=result["covariance"].as_array()) {
        const auto size=report->estimate.size();
        if (matrix->size()!=size)
            return {};
        report->correlation.assign(size,std::vector<double>(size,missing));
        for (std::size_t i=0;i<size;++i) {
            const auto *row=matrix->get(i)->as_array();
            if (!row || row->size()!=size)
                return {};
            auto &values=report->covariance.emplace_back();
            for (std::size_t j=0;j<size;++j) {
                const auto value=row->get(j)->value<double>();
                if (!value || std::isinf(*value))
                    return {};
                values.push_back(*value);
                const auto scale=report->deviation[i]*report->deviation[j];
                if (scale>0)
                    report->correlation[i][j]=std::clamp(*value/scale,-1.,1.);
            }
        }
    }
    return report;
}

void showUncertaintyReport(QWidget *parent,const UncertaintyReport &report) {
    std::vector<Sheet> sheets;
    Rows parameters{{"Parameter","Estimate","Standard deviation","Lower interval","Upper interval"}};
    for (qsizetype i=0;i<report.names.size();++i)
        parameters.append({report.names[i],report.estimate[i],report.deviation[i],report.lower[i],report.upper[i]});
    sheets.push_back({"Parameters",std::move(parameters)});
    sheets.push_back({"Covariance",matrixRows(report.names,report.covariance)});
    sheets.push_back({"Correlation",matrixRows(report.names,report.correlation)});
    Rows summary{{"Analysis"},{report.summary}};
    for (const auto &warning:report.warnings)
        summary.append({warning});

    QDialog dialog(parent);
    dialog.setWindowTitle("Uncertainty analysis report");
    auto *layout=new QVBoxLayout(&dialog);
    auto *description=new QLabel(report.summary);
    description->setWordWrap(true);
    layout->addWidget(description);
    auto *tabs=new QTabWidget;
    for (const auto &sheet:sheets)
        tabs->addTab(reportTable(sheet.rows),sheet.name);
    if (!report.warnings.isEmpty()) {
        auto *warnings=new QPlainTextEdit(report.warnings.join('\n'));
        warnings->setReadOnly(true);
        tabs->addTab(warnings,"Warnings");
    }
    layout->addWidget(tabs,1);
    auto *actions=new QDialogButtonBox(QDialogButtonBox::Close);
    auto *exportButton=actions->addButton("Export XLSX…",QDialogButtonBox::ActionRole);
    layout->addWidget(actions);
    QObject::connect(actions,&QDialogButtonBox::rejected,&dialog,&QDialog::reject);
    sheets.push_back({"Summary",std::move(summary)});
    QObject::connect(exportButton,&QPushButton::clicked,&dialog,[&] {
        auto path=QFileDialog::getSaveFileName(&dialog,"Export uncertainty report","uncertainty.xlsx",
                                               "Excel workbook (*.xlsx)");
        if (path.isEmpty())
            return;
        if (!path.endsWith(".xlsx",Qt::CaseInsensitive))
            path+=".xlsx";
        try {
            writeWorkbook(path,sheets);
        } catch (const std::exception &error) {
            QMessageBox::warning(&dialog,"Export uncertainty report",QString::fromUtf8(error.what()));
        }
    });
    dialog.resize(900,510);
    dialog.exec();
}
}
