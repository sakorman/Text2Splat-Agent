"""Extract ordered observations from a single image-conditioned camera move."""
import io

import av


def sample_orbit(raw, count=12, *, record_source=None):
    # Count decoded frames rather than trusting a container's nominal frame rate.
    def frames():
        with av.open(io.BytesIO(raw), format="mov", options={"protocol_whitelist": "pipe"}) as clip:
            stream = clip.streams.video[0]
            if not 0 < stream.width * stream.height <= 4096 * 2160:
                raise ValueError("环拍视频尺寸异常")
            for index, frame in enumerate(clip.decode(stream)):
                if index >= 600:
                    raise ValueError("环拍视频超过帧数限制")
                yield frame

    try:
        total = sum(1 for _ in frames())
        if total < count:
            raise ValueError("环拍可解码帧数不足")
        selected = [round(i * (total - 1) / (count - 1)) for i in range(count)]
        if record_source is not None:
            record_source(raw, total, selected)
        for i, frame in enumerate(frames()):
            if i in selected:
                buf = io.BytesIO()
                frame.to_image().save(buf, "PNG")
                yield buf.getvalue()
    except (av.FFmpegError, IndexError):
        raise ValueError("无法解码环拍视频") from None
