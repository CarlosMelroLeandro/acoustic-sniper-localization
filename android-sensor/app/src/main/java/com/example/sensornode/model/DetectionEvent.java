package com.example.sensornode.model;

/**
 * JSON payload for POST /api/events/
 *
 * Field names match the Django serializer exactly.
 * dt_local  = t_MB − t_SW  [seconds], always > 0  (SW arrives first)
 * t_mb_utc  = wall-clock epoch of the muzzle blast [seconds since Unix epoch]
 */
public class DetectionEvent {
    public String sensor_id;
    public String shot_id        = null;   // null → server creates a new Shot or groups by time
    public float  dt_local;                // Δt = t_MB − t_SW  [s]
    public double t_mb_utc;               // UTC epoch of MB [s]
    public float  clock_offset_s = 0.0f;  // NTP offset estimate (0 for MVP)
    public float  confidence;             // min(P_SW, P_MB) from CNN

    public DetectionEvent(String sensorId,
                          float  dtLocal,
                          double tMbUtc,
                          float  confidence) {
        this.sensor_id  = sensorId;
        this.dt_local   = dtLocal;
        this.t_mb_utc   = tMbUtc;
        this.confidence = confidence;
    }
}
