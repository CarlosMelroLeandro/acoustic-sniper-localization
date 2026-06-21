from rest_framework import serializers
from .models import SensorRegistry, SensorEvent, Shot


class SensorRegistrySerializer(serializers.ModelSerializer):
    class Meta:
        model  = SensorRegistry
        fields = ['sensor_id', 'pos_x', 'pos_y', 'pos_z', 'registered_at']
        read_only_fields = ['registered_at']


class SensorEventSerializer(serializers.ModelSerializer):
    """
    Used for inbound POST /api/events/ payloads.

    shot_id is write-only (used to look up / create the Shot).
    sensor_id is write-only (used to look up the SensorRegistry row).
    Both are resolved in the view before calling .save().
    """
    shot_id   = serializers.CharField(max_length=128, required=False,
                                      write_only=True, allow_null=True,
                                      default=None)
    sensor_id = serializers.CharField(max_length=64, write_only=True)

    class Meta:
        model  = SensorEvent
        fields = ['sensor_id', 'shot_id', 'dt_local', 't_mb_utc',
                  'clock_offset_s', 'confidence']

    def validate_dt_local(self, value):
        if value <= 0:
            raise serializers.ValidationError("dt_local must be positive.")
        return value

    def validate_confidence(self, value):
        if not (0.0 <= value <= 1.0):
            raise serializers.ValidationError("confidence must be in [0, 1].")
        return value


class ShotResultSerializer(serializers.ModelSerializer):
    """Outbound representation of a Shot, including its events."""
    events = serializers.SerializerMethodField()

    class Meta:
        model  = Shot
        fields = ['shot_id', 'status', 'created_at', 'solved_at',
                  'Z_x', 'Z_y', 'Z_z', 'U_x', 'U_y', 'U_z',
                  'rmse', 'cond_j', 'mach', 'tau_c',
                  'error_msg', 'events']

    def get_events(self, obj):
        return [
            {
                'sensor_id':  e.sensor_id,
                'dt_local':   e.dt_local,
                't_mb_utc':   e.t_mb_utc,
                'confidence': e.confidence,
            }
            for e in obj.events.all()
        ]


class LocalizeRequestSerializer(serializers.Serializer):
    shot_id  = serializers.CharField(max_length=128)
    mach     = serializers.FloatField(min_value=1.01, max_value=6.0, required=False)
    tau_c    = serializers.FloatField(min_value=-40.0, max_value=60.0, required=False)
    n_random = serializers.IntegerField(min_value=1, max_value=500, required=False)
