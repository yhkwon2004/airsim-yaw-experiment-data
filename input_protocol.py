"""Input timing rules shared by the fault benchmark and its audit."""

SYNC_NS = 8_000_000


def stereo_indices(frame, condition):
    if condition == "stereo_hold" and frame in (12, 13):
        return 11, 11
    if condition in ("right_delay", "combined") and (9 <= frame <= 12 or 16 <= frame <= 17):
        return frame, frame - 2
    return frame, frame
