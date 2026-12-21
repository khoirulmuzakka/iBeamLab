#include "sigmacalc.h"

#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QUrlQuery>
#include <cmath>
#include <stdexcept>

namespace ibeamsim_gui {
QUrl sigmaCalcRequest(const QString &target, const QString &reaction, double angle) {
    QUrl url("https://nds.iaea.org/exfor/ibandl");
    QUrlQuery query;
    query.addQueryItem("Element",target);
    query.addQueryItem("angle",QString::number(angle,'g',15));
    query.addQueryItem("reaction",reaction);
    query.addQueryItem("json",{});
    url.setQuery(query);
    return url;
}

QByteArray sigmaCalcR33(const QByteArray &response, const QUrl &source) {
    const auto json=QJsonDocument::fromJson(response).object();
    const auto datasets=json["datasets"].toArray();
    if (json["format"].toString()!="r33json-0.1" || datasets.size()!=1)
        throw std::runtime_error("SigmaCalc did not return one supported dataset");
    const auto dataset=datasets.first().toObject();
    if (!dataset["Source"].toString().contains("SigmaCalc",Qt::CaseInsensitive))
        throw std::runtime_error("The response did not identify SigmaCalc as its data source");
    QByteArray result;
    const auto number=[](const QJsonValue &value) {
        if (!value.isDouble() || !std::isfinite(value.toDouble()))
            throw std::runtime_error("SigmaCalc returned an invalid numeric field");
        return QByteArray::number(value.toDouble(),'g',17);
    };
    for (const auto *key : {"Version","Source","Reaction","Distribution","Units","Composition",
                             "Name","Theta","Qvalue","Masses","Zeds","Sigfactors","Enfactors"}) {
        const auto value=dataset[QString::fromLatin1(key)];
        if (value.isUndefined() || value.isNull())
            continue;
        result+=QByteArray(key)+":";
        if (value.isArray()) {
            for (const auto &item:value.toArray())
                result+=" "+number(item);
        } else if (value.isDouble()) {
            result+=" "+number(value);
        } else if (value.isString()) {
            auto field=value.toString().toUtf8();
            field.replace('\n',' ').replace('\r',' ');
            result+=" "+field;
        } else {
            throw std::runtime_error("SigmaCalc returned an unsupported header field");
        }
        result+='\n';
    }
    result+="Comment: Retrieved from "+source.toEncoded()+"\nData:\n";
    for (const auto &point:dataset["Data"].toArray()) {
        const auto row=point.toArray();
        if (row.size()!=4)
            throw std::runtime_error("SigmaCalc returned an invalid data row");
        result+=number(row[0])+" "+number(row[1])+" "+number(row[2])+" "+number(row[3])+"\n";
    }
    result+="EndData:\n";
    return result;
}
}
