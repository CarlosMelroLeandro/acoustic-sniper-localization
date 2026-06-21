from django.db import models


class SensorRegistry(models.Model):
    """
    One row per physical microphone.  The position must be registered before
    the sensor can submit events.
    """
    sensor_id = models.CharField(max_length=64, unique=True)
    # Position in a local ENU (East-North-Up) coordinate frame [metres].
    pos_x = models.FloatField()
    pos_y = models.FloatField()
    pos_z = models.FloatField(default=1.0)
    registered_at = models.DateTimeField(auto_now_add=True)

    def position(self):
        return [self.pos_x, self.pos_y, self.pos_z]

    def __str__(self):
        return f"{self.sensor_id} ({self.pos_x:.1f}, {self.pos_y:.1f}, {self.pos_z:.1f})"


class Shot(models.Model):
    """
    Groups all sensor events belonging to a single gunshot, and stores the
    localization result once computed.
    """
    STATUS_OPEN      = 'open'       # collecting events
    STATUS_SOLVED    = 'solved'     # localization succeeded
    STATUS_FAILED    = 'failed'     # solver returned an error
    STATUS_CHOICES = [
        (STATUS_OPEN,   'Open'),
        (STATUS_SOLVED, 'Solved'),
        (STATUS_FAILED, 'Failed'),
    ]

    shot_id    = models.CharField(max_length=128, unique=True)
    status     = models.CharField(max_length=10, choices=STATUS_CHOICES,
                                  default=STATUS_OPEN)
    created_at = models.DateTimeField(auto_now_add=True)
    solved_at  = models.DateTimeField(null=True, blank=True)

    # ── localization result ───────────────────────────────────────────────────
    # Shooter position [m] in the same ENU frame as the sensors.
    Z_x = models.FloatField(null=True, blank=True)
    Z_y = models.FloatField(null=True, blank=True)
    Z_z = models.FloatField(null=True, blank=True)

    # Bullet direction unit vector.
    U_x = models.FloatField(null=True, blank=True)
    U_y = models.FloatField(null=True, blank=True)
    U_z = models.FloatField(null=True, blank=True)

    rmse     = models.FloatField(null=True, blank=True)   # forward-model RMSE [s]
    cond_j   = models.FloatField(null=True, blank=True)   # condition number of Jacobian
    error_msg = models.TextField(blank=True, default='')

    # Physical parameters used by the solver.
    mach  = models.FloatField(default=2.67)
    tau_c = models.FloatField(default=25.0)

    def __str__(self):
        return f"Shot {self.shot_id} [{self.status}]"


class SensorEvent(models.Model):
    """
    One acoustic detection event from one sensor: the time difference Δt_k
    between the muzzle blast and the shockwave, plus an optional absolute
    muzzle-blast timestamp for TDOA methods.
    """
    shot      = models.ForeignKey(Shot, on_delete=models.CASCADE,
                                  related_name='events')
    sensor    = models.ForeignKey(SensorRegistry, on_delete=models.PROTECT,
                                  to_field='sensor_id',
                                  db_column='sensor_id')

    # Δt_k = t_MB − t_SW measured locally [seconds].  Must be > 0.
    dt_local   = models.FloatField()

    # Absolute UTC timestamp of the muzzle blast (from GPS/NTP).  Optional.
    t_mb_utc   = models.FloatField(null=True, blank=True)

    # Estimated clock offset of this sensor relative to UTC [seconds].
    clock_offset_s = models.FloatField(default=0.0)

    # Detector confidence score [0, 1].
    confidence = models.FloatField(default=1.0)

    received_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        # One event per sensor per shot.
        unique_together = ('shot', 'sensor')

    def __str__(self):
        return f"Event {self.sensor_id} / {self.shot.shot_id}  Δt={self.dt_local:.4f}s"
