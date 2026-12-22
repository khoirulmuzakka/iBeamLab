#include "catalog.h"

#include <QCryptographicHash>
#include <QDataStream>
#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <QSaveFile>
#include <QStandardPaths>
#include <algorithm>
#include <map>

namespace ibeamsim_gui {
namespace {
constexpr quint32 formatVersion=8;

struct Record {
    qint64 modified=0, size=0;
    ibeamsim::R33Metadata metadata{};
    QString error;
};

QDataStream &operator<<(QDataStream &out,const ibeamsim::Ion &ion) {
    return out << qint32(ion.atomicNumber) << qint32(ion.massNumber) << ion.massU;
}
QDataStream &operator>>(QDataStream &in,ibeamsim::Ion &ion) {
    qint32 z=0,a=0;
    in >> z >> a >> ion.massU;
    ion.atomicNumber=z;
    ion.massNumber=a;
    return in;
}
QDataStream &operator<<(QDataStream &out,const Record &record) {
    const auto &m=record.metadata;
    return out << record.modified << record.size << record.error << m.channel.projectile
               << m.channel.target << m.channel.first << m.channel.second << m.channel.qKeV
               << QString::fromStdString(m.reaction) << m.labAngleDegrees << m.minimumKeV
               << m.maximumKeV << qint32(m.publicationYear) << qint32(m.kind)
               << QString::fromStdString(m.naturalElement) << qint32(m.enrichedMassNumber);
}
QDataStream &operator>>(QDataStream &in,Record &record) {
    auto &m=record.metadata;
    QString reaction, naturalElement;
    qint32 year=0,kind=0,enrichedMassNumber=0;
    in >> record.modified >> record.size >> record.error >> m.channel.projectile
       >> m.channel.target >> m.channel.first >> m.channel.second >> m.channel.qKeV
       >> reaction >> m.labAngleDegrees >> m.minimumKeV >> m.maximumKeV >> year >> kind >> naturalElement
       >> enrichedMassNumber;
    m.reaction=reaction.toStdString();
    m.publicationYear=year;
    m.kind=static_cast<ibeamsim::R33DataKind>(kind);
    m.naturalElement=naturalElement.toStdString();
    m.enrichedMassNumber=enrichedMassNumber;
    return in;
}

using Cache=std::map<QString,Record>;
Cache loadCache(const QString &path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly))
        return {};
    QDataStream in(&file);
    in.setVersion(QDataStream::Qt_6_0);
    quint32 version=0,count=0;
    in >> version >> count;
    if (version!=formatVersion || count>1000000)
        return {};
    Cache cache;
    for (quint32 i=0;i<count && in.status()==QDataStream::Ok;++i) {
        QString path;
        Record item;
        in >> path >> item;
        cache.emplace(std::move(path),std::move(item));
    }
    return in.status()==QDataStream::Ok ? std::move(cache) : Cache{};
}

void saveCache(const QString &path,const Cache &cache) {
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly))
        return;
    QDataStream out(&file);
    out.setVersion(QDataStream::Qt_6_0);
    out << formatVersion << quint32(cache.size());
    for (const auto &[name,item]:cache)
        out << name << item;
    if (out.status()==QDataStream::Ok)
        file.commit();
}
}

void scanCatalog(QPromise<Catalog> &promise, fs::path root,std::shared_ptr<std::atomic_bool> stop) {
    Catalog catalog;
    std::vector<fs::path> paths;
    std::error_code error;
    for (fs::recursive_directory_iterator it(root,fs::directory_options::skip_permission_denied,error),end;
         it!=end && !error && !*stop; it.increment(error)) {
        std::error_code typeError;
        if (it->is_regular_file(typeError) &&
            displayPath(it->path().extension()).compare(".r33",Qt::CaseInsensitive)==0)
            paths.push_back(it->path());
    }
    if (error)
        catalog.diagnostics << QString::fromStdString(error.message());
    const auto cacheDirectory=QStandardPaths::writableLocation(QStandardPaths::CacheLocation);
    const auto hash=QCryptographicHash::hash(QDir(displayPath(root)).canonicalPath().toUtf8(),
                                              QCryptographicHash::Sha256).toHex();
    const auto cachePath=QDir(cacheDirectory).filePath("r33-"+QString::fromLatin1(hash)+".dat");
    const auto old=cacheDirectory.isEmpty() ? Cache{} : loadCache(cachePath);
    Cache updated;
    promise.setProgressRange(0,static_cast<int>(paths.size()));
    int processed=0;
    for (const auto &path:paths) {
        if (*stop)
            break;
        const auto relative=displayPath(path.lexically_relative(root));
        const QFileInfo info(displayPath(path));
        Record item;
        item.modified=info.lastModified().toMSecsSinceEpoch();
        item.size=info.size();
        if (const auto previous=old.find(relative);
            previous!=old.end() && previous->second.modified==item.modified && previous->second.size==item.size) {
            item=previous->second;
        } else {
            try {
                item.metadata=ibeamsim::inspect_r33(path);
            } catch (const std::exception &exception) {
                item.error=QString::fromUtf8(exception.what());
            }
        }
        if (item.error.isEmpty())
            catalog.entries.push_back({path,item.metadata});
        else
            catalog.diagnostics << relative+" — "+item.error;
        updated.emplace(relative,std::move(item));
        promise.setProgressValue(++processed);
    }
    if (!*stop && !error && !cacheDirectory.isEmpty() && QDir().mkpath(cacheDirectory))
        saveCache(cachePath,updated);
    std::sort(catalog.entries.begin(),catalog.entries.end(),[](const auto &a,const auto &b) {
        return std::tie(a.metadata.channel.target.atomicNumber,a.metadata.channel.target.massNumber,
                        a.metadata.reaction,a.metadata.minimumKeV,a.metadata.maximumKeV,a.path) <
               std::tie(b.metadata.channel.target.atomicNumber,b.metadata.channel.target.massNumber,
                        b.metadata.reaction,b.metadata.minimumKeV,b.metadata.maximumKeV,b.path);
    });
    promise.addResult(std::move(catalog));
}
}
