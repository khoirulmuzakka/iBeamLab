#pragma once
#include "project.h"
#include <QPromise>
#include <QStringList>
#include <atomic>

namespace ibeamsim_gui {
struct CatalogEntry {
    fs::path path;
    ibeamsim::R33Metadata metadata;
};
struct Catalog {
    std::vector<CatalogEntry> entries;
    QStringList diagnostics;
};

void scanCatalog(QPromise<Catalog> &, fs::path root, std::shared_ptr<std::atomic_bool> stop);
}
