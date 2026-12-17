#include "system_monitor.h"
#include <iostream>
#include <iomanip>
#include <thread>
#include <sys/stat.h>
#include <sys/sysmacros.h>

SystemMonitor::SystemMonitor(const std::string& device_name) 
    : device_name_(device_name), initialized_(false) {
}

bool SystemMonitor::initialize() {
    if (device_name_.empty()) {
        std::cerr << "No device name specified" << std::endl;
        return false;
    }
    
    std::cout << "Monitoring device: " << device_name_ << std::endl;
    
    std::ifstream file("/proc/diskstats");
    if (!file.is_open()) {
        std::cerr << "Cannot open /proc/diskstats" << std::endl;
        return false;
    }
    
    std::string line;
    bool device_found = false;
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        std::string major, minor, dev_name;
        iss >> major >> minor >> dev_name;
        
        if (dev_name == device_name_) {
            device_found = true;
            uint64_t fields[11];
            for (int i = 0; i < 11; i++) {
                iss >> fields[i];
            }
            std::cout << "Device " << device_name_ << " found. Current stats: "
                     << "reads=" << fields[0] << " writes=" << fields[4] << std::endl;
            break;
        }
    }
    
    if (!device_found) {
        std::cerr << "Device " << device_name_ << " not found in /proc/diskstats" << std::endl;
        return false;
    }
    
    uint64_t dummy1, dummy2, dummy3, dummy4, dummy5;
    if (!parseDeviceStats(dummy1, dummy2, dummy3, dummy4, dummy5)) {
        return false;
    }
    
    initialized_ = true;
    reset();
    return true;
}

void SystemMonitor::reset() {
    if (!initialized_) return;
    
    last_time_ = std::chrono::steady_clock::now();
    parseDeviceStats(last_read_ios_, last_write_ios_, 
                    last_read_sectors_, last_write_sectors_, last_io_ticks_);
}

bool SystemMonitor::parseDeviceStats(uint64_t& read_ios, uint64_t& write_ios, 
                                    uint64_t& read_sectors, uint64_t& write_sectors, 
                                    uint64_t& io_ticks) {
    std::ifstream file("/proc/diskstats");
    if (!file.is_open()) {
        return false;
    }
    
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        std::string major, minor, dev_name;
        iss >> major >> minor >> dev_name;
        
        if (dev_name == device_name_) {
            uint64_t fields[11];
            for (int i = 0; i < 11; i++) {
                if (!(iss >> fields[i])) {
                    return false;
                }
            }
            
            // /proc/diskstats format:
            // field 0: reads completed
            // field 2: sectors read  
            // field 4: writes completed
            // field 6: sectors written
            // field 9: time spent doing I/Os (ms)
            read_ios = fields[0];
            read_sectors = fields[2];
            write_ios = fields[4];  
            write_sectors = fields[6];
            io_ticks = fields[9];
            
            return true;
        }
    }
    
    return false;
}

IOPSStats SystemMonitor::getIOPSStats() {
    IOPSStats stats = {0, 0, 0, 0, 0, 0};
    
    if (!initialized_) {
        return stats;
    }
    
    auto current_time = std::chrono::steady_clock::now();
    uint64_t current_read_ios, current_write_ios;
    uint64_t current_read_sectors, current_write_sectors, current_io_ticks;
    
    if (!parseDeviceStats(current_read_ios, current_write_ios, 
                         current_read_sectors, current_write_sectors, current_io_ticks)) {
        return stats;
    }
    
    auto time_diff = std::chrono::duration_cast<std::chrono::milliseconds>(
        current_time - last_time_).count();
    
    if (time_diff <= 0) {
        return stats;
    }
    
    double time_diff_sec = time_diff / 1000.0;
    
    stats.read_iops = (current_read_ios - last_read_ios_) / time_diff_sec;
    stats.write_iops = (current_write_ios - last_write_ios_) / time_diff_sec;
    stats.total_iops = stats.read_iops + stats.write_iops;
    
    const double sector_size = 512.0;
    const double mb_divisor = 1024.0 * 1024.0;
    
    stats.read_bandwidth_mb = ((current_read_sectors - last_read_sectors_) * sector_size) / 
                             (time_diff_sec * mb_divisor);
    stats.write_bandwidth_mb = ((current_write_sectors - last_write_sectors_) * sector_size) / 
                              (time_diff_sec * mb_divisor);
    
    stats.util_percent = ((current_io_ticks - last_io_ticks_) * 100.0) / time_diff;
    if (stats.util_percent > 100.0) stats.util_percent = 100.0;
    
    last_time_ = current_time;
    last_read_ios_ = current_read_ios;
    last_write_ios_ = current_write_ios;
    last_read_sectors_ = current_read_sectors;
    last_write_sectors_ = current_write_sectors;
    last_io_ticks_ = current_io_ticks;
    
    return stats;
}

std::vector<std::string> SystemMonitor::getAvailableDevices() {
    std::vector<std::string> devices;
    std::ifstream file("/proc/diskstats");
    if (!file.is_open()) {
        return devices;
    }
    
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        std::string major, minor, dev_name;
        iss >> major >> minor >> dev_name;
        
        if (!dev_name.empty()) {
            devices.push_back(dev_name);
        }
    }
    
    return devices;
}

std::string SystemMonitor::detectDeviceForPath(const std::string& path) {
    return "";
}