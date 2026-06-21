Based on the uploaded article (ISPCS 2019: *Exploiting Smartphone Peripherals for Precise Time Synchronization* by Sandha et al., UCLA), here is a rigorous, detailed, and transparent technical report regarding the achievable synchronization performance on Android smartphones.

---

# Technical Report: Precision Time Synchronization Performance on Android Smartphones

**Source:** Sandha, S. S., Noor, J., Anwar, F. M., & Srivastava, M. (2019). Exploiting Smartphone Peripherals for Precise Time Synchronization. *IEEE International Symposium on Precision Clock Synchronization for Measurement, Control, and Communication (ISPCS)*.

**Objective:** To quantify the precision, variability, and cross-peripheral utility of clock synchronization techniques using Audio, Wi-Fi (NTP), and Bluetooth Low Energy (BLE) peripherals on commodity Android devices.

---

## 1. Executive Summary

The paper demonstrates that while absolute ground-truth synchronization is unattainable on commercial smartphones due to OS-level restrictions, **peripheral-specific synchronization yields highly predictable precision**. 

- **Audio (Receiver-to-Receiver):** Achieves the highest precision, with **86% of sync attempts within ±200 µs**.
- **Wi-Fi (Sender-to-Receiver via NTP):** Achieves **95% of sync attempts within ±1000 µs (1 ms)** under controlled local network conditions.
- **BLE (Sender-to-Receiver via NTP):** Achieves **85% of sync attempts within ±3000 µs (3 ms)**.

A critical finding is that synchronization precision degrades significantly when clocks synced via one peripheral are used to timestamp events arriving via a different peripheral, particularly across heterogeneous hardware (e.g., Nexus vs. Pixel).

---

## 2. Methodology & Experimental Rigor

### 2.1. Testbed Configuration
- **Devices:** 2 x Google Pixel 3 and 2 x LG Nexus 5X.
- **Reference Clock:** One Pixel 3 was designated as the master reference device. All other devices (3 slaves) synchronized their monotonic system clocks relative to this master.
- **System Control:** All OS-level automatic sync attempts (e.g., NITZ, standard NTP) were disabled to isolate the experimental variables.
- **Sample Size:** Each synchronization technique was repeated over **100+ attempts** per comparison to generate statistically significant confidence intervals.

### 2.2. Synchronization Protocols
- **Audio:** Utilized a **Receiver-to-Receiver (R2R)** approach. A broadcasted audio chirp is observed by all devices. Kernel-level system timestamping is available for audio, drastically reducing jitter.
- **Wi-Fi & BLE:** Utilized a **Sender-to-Receiver (S2R)** approach based on the Network Time Protocol (NTP). Timestamping occurs strictly at the **application layer**, as Android does not expose hardware-level timestamps for wireless packets.

### 2.3. Evaluation Framework (Transparency on "Average")
The paper explicitly states that calculating a "true" offset is impossible without a hardware baseline. Therefore, they employ two distinct evaluation axes:

1.  **Variability Evaluation (Precision):** Repeated sync attempts are plotted over time. A linear regression line is calculated to compensate for the *relative clock drift* (differences in oscillator frequencies). The **sync error** is defined as the residual difference between the recorded offset and this regression line. *This is the most accurate metric for "average jitter"*.
2.  **Cross-Peripheral Evaluation:** Compares offsets calculated by two different peripherals simultaneously (e.g., Audio offset vs. Wi-Fi offset) using Equation 3 from the paper to quantify how well one sync method translates to other sensors.

---

## 3. Detailed Performance Metrics (The "Average" Values)

### 3.1. Same-Peripheral Synchronization (Best-Case Scenario)
When an application timestamps events that occur on the *same* peripheral used for synchronization:

| Peripheral | Precision (Sync Error) | Round-Trip Time (RTT) / Spread | Confidence |
| :--- | :--- | :--- | :--- |
| **Audio** | **±200 µs** | Total spread ~1 ms | 86% of attempts |
| **Wi-Fi (Local NTP)** | **±1000 µs (1 ms)** | Total spread ~3 ms (RTT: 4–8 ms) | 95% of attempts |
| **BLE** | **±3000 µs (3 ms)** | Total spread ~20 ms (RTT: 35–50 ms) | 85% of attempts |

**Interpretation for a Group of 10:** If you deploy these methods across 10 identical Android devices (e.g., all Pixel 3s) in a quiet room, the *average* expected timestamp jitter (standard deviation) for a simultaneous event will follow these distributions. The median offset will be near zero, but ~5% to 15% of devices may exhibit outliers within the spreads mentioned above.

### 3.2. Cross-Peripheral Synchronization (Critical Limitation)
If clocks are synchronized using **Audio**, but the application timestamps **Wi-Fi** packets (or vice-versa), the offset calculation inherits the mismatch in stack latencies.

**Table 1 Analysis (95% Confidence Intervals):**

| Comparison | Pixel 3 vs Pixel 3 (Same Hardware) | Nexus 5X vs Pixel 3 (Heterogeneous) |
| :--- | :--- | :--- |
| **Audio vs Wi-Fi** | 1.51 ± 1.50 ms | ~13.12 ± 1.50 ms |
| **Audio vs BLE** | 2.20 ± 5.06 ms | ~13.85 ± 4.00 ms |
| **Wi-Fi vs BLE** | 0.51 ± 5.06 ms | ~0.65 ± 5.00 ms |

**Key Takeaway:** 
- On **identical hardware**, audio sync can decently timestamp Wi-Fi events (error ~1.5 ms).
- On **mixed hardware** (e.g., a group of 10 random Android models), **audio sync fails catastrophically to timestamp wireless events**, introducing a fixed bias of **~13 ms** due to differing audio pipeline latencies. Wi-Fi and BLE, however, remain reasonably consistent across hardware variations.

---

## 4. The Clock Drift Factor (Long-term Stability)

The paper highlights that synchronization is not a one-time fix. Over one hour, the relative clock drift between devices caused a linear deviation in offsets (Figure 2). 

- The average relative drift rate is not explicitly given as a single PPM (Parts Per Million) number, but the regression lines show that drift is a dominant factor over long periods.
- **Implication for 10 devices:** To maintain the averages cited above (µs to low ms), synchronization must be repeated periodically. If left unsynchronized for hours, the average offset will drift into tens of milliseconds.

---

## 5. Trade-offs, Recommendations & Transparency Notes

### 5.1. Selection Guide (As per the Paper)
- **Choose Audio** if: You need the highest precision (< 1ms), all devices are homogeneous (same make/model), and the environment has a high Signal-to-Noise Ratio (SNR). *Do not use it for cross-peripheral timestamping on mixed devices.*
- **Choose Wi-Fi** if: You need a general-purpose, flexible, infrastructure-free sync (local network). It offers a solid 1 ms average precision without occupying microphones or Bluetooth radios.
- **Choose BLE** only if: Energy efficiency is the absolute priority, or you are interfacing with BLE-only wearables. The 3 ms average jitter is the worst of the three.

### 5.2. Transparency & Limitations of the Study
To ensure a rigorous interpretation, the following constraints must be explicitly stated:

1.  **Hardware Dependency:** The quoted averages are strictly valid for the tested devices (Pixel 3, Nexus 5X). Other vendors (Samsung, Huawei, OnePlus) with different audio codecs or Wi-Fi chipsets may exhibit entirely different baseline latencies.
2.  **Network Dependency:** The Wi-Fi average of **1 ms** was achieved over a controlled campus network with a dedicated local NTP server (17.253.26.253). In congested public Wi-Fi or over the WAN (internet), the average error reverts to the standard tens-of-milliseconds range cited in the introduction.
3.  **Application Load:** The paper warns that timestamping delays are symmetric *only when* devices possess the same kernel and application load. If a device in the group is under heavy CPU load, its peripheral stack latency increases, breaking the symmetry and invalidating the average offset.
4.  **Absolute vs. Relative Sync:** These methods synchronize the *monotonic* clocks relative to a master. They do not provide absolute UTC time with the same precision; the averages refer to inter-device relative error.

---

## 6. Conclusion for a 10-Device Group

For a group of 10 Android smartphones, the "average synchronization" is not a single number but a function of the chosen physical layer:

- **Best Average (Audio):** ~ **200 µs** (given identical models and quiet acoustics).
- **Practical Average (Wi-Fi):** ~ **1 ms** (most balanced solution for local deployments).
- **Fallback Average (BLE):** ~ **3 ms** (if power is critical).

**Crucially:** If the 10 devices are a mix of different manufacturers, **the average error across sensors will exceed 13 ms** unless Wi-Fi or BLE is used exclusively for both sync and timestamping. To achieve the microsecond averages across all sensors, the paper recommends synchronizing *each peripheral independently* against the reference device, rather than relying on a single cross-peripheral master clock.
