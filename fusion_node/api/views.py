"""
Fusion Node API views.

Endpoints
---------
  POST   /api/sensors/              Register a sensor (position)
  GET    /api/sensors/              List registered sensors
  POST   /api/events/               Submit a detection event
  POST   /api/localize/             Trigger localization for a shot_id
  GET    /api/result/<shot_id>/     Get localization result
  GET    /api/shots/                List all shots (debug)
"""

from __future__ import annotations

import time
from django.conf    import settings
from django.utils   import timezone
from rest_framework import status
from rest_framework.response  import Response
from rest_framework.views     import APIView

from .models      import SensorRegistry, SensorEvent, Shot
from .serializers import (SensorRegistrySerializer, SensorEventSerializer,
                           ShotResultSerializer, LocalizeRequestSerializer)
from .localize    import run_algorithm_c


# ─────────────────────────────────────────────────────────────────────────────
# Helper: find or create a Shot for an incoming event
# ─────────────────────────────────────────────────────────────────────────────

def _get_or_create_shot(shot_id_hint: str | None,
                        t_mb_utc: float | None,
                        mach: float,
                        tau_c: float) -> Shot:
    """
    If shot_id_hint is provided and the Shot already exists, return it.
    If it doesn't exist yet, create it with that id.

    If no hint is given, look for an open Shot whose events' t_mb_utc values
    are all within SHOT_GROUP_WINDOW_S of the new event's t_mb_utc (or
    created_at if t_mb_utc is absent).  Create a new Shot if none qualifies.
    """
    window = getattr(settings, 'SHOT_GROUP_WINDOW_S', 2.0)

    if shot_id_hint:
        shot, _ = Shot.objects.get_or_create(
            shot_id  = shot_id_hint,
            defaults = {'mach': mach, 'tau_c': tau_c},
        )
        return shot

    # Auto-grouping by t_mb_utc proximity
    ref_time = t_mb_utc if t_mb_utc is not None else time.time()
    open_shots = Shot.objects.filter(status=Shot.STATUS_OPEN).order_by('-created_at')
    for shot in open_shots:
        events = shot.events.all()
        if not events.exists():
            return shot   # empty open shot — reuse it
        # Use t_mb_utc if all events have it, otherwise use created_at epoch
        times = [
            e.t_mb_utc if e.t_mb_utc is not None
            else e.received_at.timestamp()
            for e in events
        ]
        if all(abs(t - ref_time) < window for t in times):
            return shot

    # No suitable open shot found — create a new one
    ts = timezone.now()
    new_id = f"shot_{ts.strftime('%Y%m%d_%H%M%S_%f')}"
    return Shot.objects.create(shot_id=new_id, mach=mach, tau_c=tau_c)


# ─────────────────────────────────────────────────────────────────────────────
# Helper: run the solver and persist the result
# ─────────────────────────────────────────────────────────────────────────────

def _solve_and_store(shot: Shot) -> Shot:
    """Run Algorithm C on all events of `shot` and persist the result."""
    events = list(shot.events.select_related('sensor').all())
    n = len(events)
    min_n = getattr(settings, 'MIN_SENSORS_TO_LOCALIZE', 4)

    if n < min_n:
        return shot   # not enough data yet

    dt_obs    = [e.dt_local for e in events]
    positions = [e.sensor.position() for e in events]
    n_random  = getattr(settings, 'DEFAULT_N_RANDOM', 60)

    try:
        res = run_algorithm_c(
            dt_obs    = dt_obs,
            positions = positions,
            mach      = shot.mach,
            tau_c     = shot.tau_c,
            n_random  = n_random,
        )
        shot.Z_x, shot.Z_y, shot.Z_z = res['Z']
        shot.U_x, shot.U_y, shot.U_z = res['U']
        shot.rmse    = res['rmse']
        shot.cond_j  = res['cond_j']
        shot.status  = Shot.STATUS_SOLVED
        shot.solved_at = timezone.now()
    except Exception as exc:
        shot.status    = Shot.STATUS_FAILED
        shot.error_msg = str(exc)

    shot.save()
    return shot


# ─────────────────────────────────────────────────────────────────────────────
# Views
# ─────────────────────────────────────────────────────────────────────────────

class SensorView(APIView):
    """POST /api/sensors/  —  register a sensor (idempotent upsert)
       GET  /api/sensors/  —  list all sensors"""

    def get(self, request):
        sensors = SensorRegistry.objects.all().order_by('sensor_id')
        return Response(SensorRegistrySerializer(sensors, many=True).data)

    def post(self, request):
        sensor_id = request.data.get('sensor_id')
        if not sensor_id:
            return Response({'error': 'sensor_id is required'},
                            status=status.HTTP_400_BAD_REQUEST)

        sensor, created = SensorRegistry.objects.update_or_create(
            sensor_id = sensor_id,
            defaults  = {
                'pos_x': request.data.get('pos_x', 0.0),
                'pos_y': request.data.get('pos_y', 0.0),
                'pos_z': request.data.get('pos_z', 1.0),
            },
        )
        code = status.HTTP_201_CREATED if created else status.HTTP_200_OK
        return Response(SensorRegistrySerializer(sensor).data, status=code)


class EventView(APIView):
    """POST /api/events/  —  submit one sensor detection event."""

    def post(self, request):
        ser = SensorEventSerializer(data=request.data)
        if not ser.is_valid():
            return Response(ser.errors, status=status.HTTP_400_BAD_REQUEST)

        sensor_id = ser.validated_data['sensor_id']
        try:
            sensor = SensorRegistry.objects.get(sensor_id=sensor_id)
        except SensorRegistry.DoesNotExist:
            return Response(
                {'error': f"Sensor '{sensor_id}' not registered. "
                          f"POST to /api/sensors/ first."},
                status=status.HTTP_404_NOT_FOUND,
            )

        mach  = getattr(settings, 'DEFAULT_MACH',  2.67)
        tau_c = getattr(settings, 'DEFAULT_TAU_C', 25.0)
        shot  = _get_or_create_shot(
            shot_id_hint = ser.validated_data.get('shot_id'),
            t_mb_utc     = ser.validated_data.get('t_mb_utc'),
            mach         = mach,
            tau_c        = tau_c,
        )

        # Upsert: replace previous event from this sensor for this shot.
        event, _ = SensorEvent.objects.update_or_create(
            shot   = shot,
            sensor = sensor,
            defaults = {
                'dt_local':       ser.validated_data['dt_local'],
                't_mb_utc':       ser.validated_data.get('t_mb_utc'),
                'clock_offset_s': ser.validated_data.get('clock_offset_s', 0.0),
                'confidence':     ser.validated_data.get('confidence', 1.0),
            },
        )

        # Auto-localize once we have enough sensors.
        min_n = getattr(settings, 'MIN_SENSORS_TO_LOCALIZE', 4)
        n_events = shot.events.count()
        if shot.status == Shot.STATUS_OPEN and n_events >= min_n:
            shot = _solve_and_store(shot)

        body = {
            'shot_id':   shot.shot_id,
            'status':    shot.status,
            'n_events':  n_events,
        }
        if shot.status == Shot.STATUS_SOLVED:
            body['result'] = {
                'Z':    [shot.Z_x, shot.Z_y, shot.Z_z],
                'U':    [shot.U_x, shot.U_y, shot.U_z],
                'rmse': shot.rmse,
            }
        return Response(body, status=status.HTTP_201_CREATED)


class LocalizeView(APIView):
    """POST /api/localize/  —  force (re-)localization for a shot_id."""

    def post(self, request):
        ser = LocalizeRequestSerializer(data=request.data)
        if not ser.is_valid():
            return Response(ser.errors, status=status.HTTP_400_BAD_REQUEST)

        shot_id = ser.validated_data['shot_id']
        try:
            shot = Shot.objects.get(shot_id=shot_id)
        except Shot.DoesNotExist:
            return Response({'error': f"shot_id '{shot_id}' not found."},
                            status=status.HTTP_404_NOT_FOUND)

        # Allow override of physical parameters for this call.
        if 'mach' in ser.validated_data:
            shot.mach = ser.validated_data['mach']
        if 'tau_c' in ser.validated_data:
            shot.tau_c = ser.validated_data['tau_c']
        # Reset status so _solve_and_store runs unconditionally.
        shot.status = Shot.STATUS_OPEN
        shot.save()

        shot = _solve_and_store(shot)

        if shot.status == Shot.STATUS_FAILED:
            return Response({'error': shot.error_msg},
                            status=status.HTTP_422_UNPROCESSABLE_ENTITY)

        return Response(ShotResultSerializer(shot).data)


class ResultView(APIView):
    """GET /api/result/<shot_id>/  —  retrieve a localization result."""

    def get(self, request, shot_id):
        try:
            shot = Shot.objects.get(shot_id=shot_id)
        except Shot.DoesNotExist:
            return Response({'error': f"shot_id '{shot_id}' not found."},
                            status=status.HTTP_404_NOT_FOUND)
        return Response(ShotResultSerializer(shot).data)


class ShotListView(APIView):
    """GET /api/shots/  —  list all shots (debug / dashboard)."""

    def get(self, request):
        shots = Shot.objects.order_by('-created_at')[:50]
        return Response(ShotResultSerializer(shots, many=True).data)
