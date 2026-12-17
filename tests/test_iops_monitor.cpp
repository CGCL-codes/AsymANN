#include "system_monitor.h"
#include <iostream>
#include <thread>
#include <chrono>
#include <iomanip>

int main() {
    std::cout << "=== IOPS Monitor Test ===" << std::endl;
    
    auto devices = SystemMonitor::getAvailableDevices();
    std::cout << "Available storage devices:" << std::endl;
    for (const auto& dev : devices) {
        std::cout << "  " << dev << std::endl;
    }
    
    SystemMonitor monitor;
    if (!monitor.initialize()) {
        std::cerr << "Failed to initialize IOPS monitor" << std::endl;
        return 1;
    }
    
    std::cout << "\nMonitoring device: " << monitor.getDeviceName() << std::endl;
    std::cout << "\nReal-time IOPS statistics (updating every 2 seconds):" << std::endl;
    std::cout << std::setw(8) << "Time" 
              << std::setw(12) << "Read IOPS" 
              << std::setw(12) << "Write IOPS" 
              << std::setw(12) << "Total IOPS"
              << std::setw(15) << "Read BW(MB/s)"
              << std::setw(15) << "Write BW(MB/s)"
              << std::setw(12) << "Util(%)" << std::endl;
    std::cout << std::string(90, '-') << std::endl;
    
    int time_elapsed = 0;
    for (int i = 0; i < 30; i++) {
        std::this_thread::sleep_for(std::chrono::seconds(2));
        time_elapsed += 2;
        
        IOPSStats stats = monitor.getIOPSStats();
        
        std::cout << std::setw(8) << time_elapsed << "s"
                  << std::setw(12) << std::fixed << std::setprecision(1) << stats.read_iops
                  << std::setw(12) << stats.write_iops
                  << std::setw(12) << stats.total_iops
                  << std::setw(15) << stats.read_bandwidth_mb
                  << std::setw(15) << stats.write_bandwidth_mb
                  << std::setw(12) << stats.util_percent << std::endl;
    }
    
    std::cout << "\nTest completed." << std::endl;
    return 0;
}