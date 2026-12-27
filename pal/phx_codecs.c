#define _POSIX_C_SOURCE 200809L

#include "phx_codecs.h"

#include <stddef.h>

_Static_assert(sizeof(PhxDecodedVideoFrame) == 72, "PhxDecodedVideoFrame ABI size mismatch");
_Static_assert(offsetof(PhxDecodedVideoFrame, pts) == 24, "PhxDecodedVideoFrame pts offset mismatch");
_Static_assert(offsetof(PhxDecodedVideoFrame, y_stride) == 32, "PhxDecodedVideoFrame y_stride offset mismatch");
_Static_assert(offsetof(PhxDecodedVideoFrame, y_ptr) == 48, "PhxDecodedVideoFrame y_ptr offset mismatch");
_Static_assert(sizeof(PhxEncodedPacket) == 40, "PhxEncodedPacket ABI size mismatch");
_Static_assert(offsetof(PhxEncodedPacket, pts) == 16, "PhxEncodedPacket pts offset mismatch");
_Static_assert(offsetof(PhxEncodedPacket, is_keyframe) == 32, "PhxEncodedPacket keyframe offset mismatch");
_Static_assert(sizeof(PhxDecodedFlac) == 32, "PhxDecodedFlac ABI size mismatch");
_Static_assert(offsetof(PhxDecodedFlac, num_samples) == 8, "PhxDecodedFlac num_samples offset");
_Static_assert(offsetof(PhxDecodedFlac, sample_rate) == 16, "PhxDecodedFlac sr offset");

uint32_t phx_codec_caps(void) {
    uint32_t caps = 0u;
#ifdef PHX_HAVE_DAV1D
    caps |= PHX_CAP_DAV1D;
#endif
#ifdef PHX_HAVE_SVTAV1
    caps |= PHX_CAP_SVTAV1;
#endif
#ifdef PHX_HAVE_OPENH264
    caps |= PHX_CAP_OPENH264;
#endif
#ifdef PHX_HAVE_OPUS
    caps |= PHX_CAP_OPUS;
#endif
#ifdef PHX_HAVE_FLAC
    caps |= PHX_CAP_FLAC;
#endif
    return caps;
}
