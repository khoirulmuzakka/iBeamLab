#include "about.h"

#include <QAction>
#include <QCoreApplication>
#include <QDesktopServices>
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMessageBox>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QPushButton>
#include <QRegularExpression>
#include <QUrl>
#include <QVersionNumber>

namespace ibeamsim_gui {
namespace {
const QUrl releases("https://github.com/khoirulmuzakka/iBeamLab/releases");
const QUrl latestRelease("https://api.github.com/repos/khoirulmuzakka/iBeamLab/releases/latest");

QVersionNumber releaseVersion(const QString &tag) {
    static const QRegularExpression pattern(
        R"(^(?:ibeam(?:sim|lab)[-_])?v?([0-9]+\.[0-9]+\.[0-9]+)(?:\+[A-Za-z0-9.-]+)?$)",
        QRegularExpression::CaseInsensitiveOption);
    const auto match=pattern.match(tag);
    return match.hasMatch() ? QVersionNumber::fromString(match.captured(1)) : QVersionNumber{};
}
}

void showAbout(QWidget *parent) {
    QMessageBox::about(parent,"About iBeamSim",
        QString("<h2>iBeamSim %1</h2>"
                "<p>Developed by Dr. Khoirul Faiq Muzakka at the Institute of Energy Materials "
                "and Devices (IMD-2), Forschungszentrum Jülich GmbH.</p>"
                "<p>Copyright © Forschungszentrum Jülich GmbH.<br>Licensed under the MIT License.</p>")
            .arg(QCoreApplication::applicationVersion().toHtmlEscaped()));
}

void openDocumentation(QWidget *parent) {
    const auto path=QCoreApplication::applicationDirPath()+"/ibeamsim_docs.pdf";
    if (!QFileInfo(path).isFile() || !QDesktopServices::openUrl(QUrl::fromLocalFile(path)))
        QMessageBox::warning(parent,"iBeamSim documentation","Could not open ibeamsim_docs.pdf.");
}

void checkForUpdates(QWidget *parent,QAction *action) {
    action->setEnabled(false);
    auto *network=new QNetworkAccessManager(action);
    QNetworkRequest request(latestRelease);
    request.setRawHeader("Accept","application/vnd.github+json");
    request.setRawHeader("User-Agent","iBeamSim");
    request.setTransferTimeout(10000);
    auto *reply=network->get(request);
    QObject::connect(reply,&QNetworkReply::finished,parent,[parent,action,network,reply] {
        const auto status=reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
        const auto networkError=reply->error();
        const auto errorMessage=reply->errorString();
        const auto tag=QJsonDocument::fromJson(reply->readAll()).object().value("tag_name").toString();
        network->deleteLater();
        action->setEnabled(true);
        const auto title="iBeamSim updates";
        if (status==404) {
            QMessageBox::information(parent,title,"No stable release is available on GitHub yet.");
            return;
        }
        if (networkError!=QNetworkReply::NoError) {
            QMessageBox::warning(parent,title,QString("Could not check for updates. %1").arg(errorMessage));
            return;
        }
        const auto installed=QCoreApplication::applicationVersion();
        const auto current=releaseVersion(installed);
        const auto latest=releaseVersion(tag);
        if (current.isNull() || latest.isNull()) {
            QMessageBox::information(parent,title,"GitHub reported a release without a comparable version tag.");
        } else if (latest<=current) {
            QMessageBox::information(parent,title,QString("iBeamSim %1 is up to date.").arg(installed));
        } else {
            QMessageBox box(QMessageBox::Information,title,
                QString("Version %1 is available. You have iBeamSim %2.").arg(latest.toString(),installed),
                QMessageBox::Close,parent);
            auto *open=box.addButton("Open releases",QMessageBox::ActionRole);
            box.exec();
            if (box.clickedButton()==open)
                QDesktopServices::openUrl(releases);
        }
    });
}
}
