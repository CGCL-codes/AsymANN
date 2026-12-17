#pragma once

#include <string>
#include <vector>
#include <chrono>
#include <fstream>
#include <sstream>

struct IOPSStats {
    double read_iops;
    double write_iops;
    double total_iops;
    double read_bandwidth_mb;  // MB/s
    double write_bandwidth_mb; // MB/s
    double util_percent;       // Device utilization percentage
};

class SystemMonitor {
private:
    std::string device_name_;
    std::chrono::steady_clock::time_point last_time_;
    uint64_t last_read_ios_;
    uint64_t last_write_ios_;
    uint64_t last_read_sectors_;
    uint64_t last_write_sectors_;
    uint64_t last_io_ticks_;
    bool initialized_;
    
    bool parseDeviceStats(uint64_t& read_ios, uint64_t& write_ios, 
                         uint64_t& read_sectors, uint64_t& write_sectors, 
                         uint64_t& io_ticks);

public:
    SystemMonitor(const std::string& device_name = "");
    
    bool initialize();
    
    IOPSStats getIOPSStats();
    
    void reset();
    
    std::string getDeviceName() const { return device_name_; }
    
    static std::vector<std::string> getAvailableDevices();
    
    static std::string detectDeviceForPath(const std::string& path);
};