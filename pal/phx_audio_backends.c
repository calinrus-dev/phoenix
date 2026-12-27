/* Phoenix Clean-Room Audio Backends: Linux ALSA, Win32 WASAPI, macOS CoreAudio, Android AAudio, Device Probe.
 * MIT OR Apache-2.0. 100% runtime dynamic loading (`dlopen` / `LoadLibraryA`), zero hard links.
 *
 * Other projects compile this file by name, so it stays one translation unit. The backend headers
 * included below hold definitions and belong to this file alone.
 */
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L

#include "phx_audio_io.h"

#include <stdlib.h>
#include <string.h>

/* Each backend also brings in <dlfcn.h> or <windows.h> for the device probe. */
#if defined(__linux__) && !defined(__ANDROID__)
#include "phx_audio_alsa.h"
#elif defined(__APPLE__)
#include "phx_audio_coreaudio.h"
#elif defined(__ANDROID__)
#include "phx_audio_aaudio.h"
#elif defined(_WIN32)
#include "phx_audio_wasapi.h"
#endif

/* ==================== Audio Device Discovery (`phoenix devices`) ==================== */

int32_t phx_audio_probe_devices(PhxAudioDeviceList* out_list) {
    if (!out_list) return PHX_AUDIO_ERR_INVALID;
    memset(out_list, 0, sizeof(*out_list));

#if defined(_WIN32)
    HMODULE ole = LoadLibraryA("ole32.dll");
    if (ole) {
        out_list->wasapi_available = 1u;
        PhxAudioDeviceInfo* d = &out_list->devices[out_list->device_count++];
        d->backend_id = PHX_AUDIO_BACKEND_WASAPI;
        d->is_default = 1u;
        d->supports_playback = 1u;
        d->supports_capture = 1u;
        d->default_sample_rate = 48000u;
        d->max_channels = 8u;
        phx_audio_str_copy(d->id, sizeof(d->id), "wasapi:default");
        phx_audio_str_copy(d->name, sizeof(d->name), "WASAPI Low-Latency Default (IAudioClient3)");
        FreeLibrary(ole);
    }
#elif defined(__APPLE__)
    PhxCoreAudioApi ca;
    if (phx_load_coreaudio(&ca)) {
        PhxCaComponentDesc desc = {
            PHX_CA_TYPE_OUTPUT, PHX_CA_SUBTYPE_DEF_OUTPUT, PHX_CA_MANUFACTURER_APPLE, 0u, 0u
        };
        if (ca.AudioComponentFindNext(NULL, &desc) != NULL && out_list->device_count < PHX_AUDIO_MAX_DEVICES) {
            PhxAudioDeviceInfo* d = &out_list->devices[out_list->device_count++];
            d->backend_id = PHX_AUDIO_BACKEND_COREAUDIO;
            d->is_default = 1u;
            d->supports_playback = 1u;
            d->supports_capture = 0u;
            d->default_sample_rate = 48000u;
            d->max_channels = 8u;
            phx_audio_str_copy(d->id, sizeof(d->id), "coreaudio:default");
            phx_audio_str_copy(d->name, sizeof(d->name), "macOS CoreAudio DefaultOutput (AudioUnit dlopen)");
        }
        dlclose(ca.lib);
    }
#elif defined(__ANDROID__)
    PhxAAudioApi aa;
    if (phx_load_aaudio(&aa)) {
        if (out_list->device_count < PHX_AUDIO_MAX_DEVICES) {
            PhxAudioDeviceInfo* d = &out_list->devices[out_list->device_count++];
            d->backend_id = PHX_AUDIO_BACKEND_AAUDIO;
            d->is_default = 1u;
            d->supports_playback = 1u;
            d->supports_capture = 0u;
            d->default_sample_rate = 48000u;
            d->max_channels = 8u;
            phx_audio_str_copy(d->id, sizeof(d->id), "aaudio:default");
            phx_audio_str_copy(d->name, sizeof(d->name), "Android AAudio Low-Latency Output (dlopen)");
        }
        dlclose(aa.lib);
    }
#else
    PhxPwApi pw;
    if (phx_audio_load_pipewire(&pw)) {
        out_list->pipewire_available = 1u;
        const char* ver = pw.pw_get_library_version ? pw.pw_get_library_version() : "0.3";
        phx_audio_str_copy(out_list->pipewire_version, sizeof(out_list->pipewire_version), ver ? ver : "0.3");
        if (out_list->device_count < PHX_AUDIO_MAX_DEVICES) {
            PhxAudioDeviceInfo* d = &out_list->devices[out_list->device_count++];
            d->backend_id = PHX_AUDIO_BACKEND_PIPEWIRE;
            d->is_default = 1u;
            d->supports_playback = 1u;
            d->supports_capture = 1u;
            d->default_sample_rate = 48000u;
            d->max_channels = 8u;
            phx_audio_str_copy(d->id, sizeof(d->id), "pipewire:default");
            phx_audio_str_copy(d->name, sizeof(d->name), "PipeWire RT Audio Graph (Default)");
        }
        dlclose(pw.lib);
    }

    PhxAlsaApi alsa;
    if (phx_load_alsa(&alsa)) {
        out_list->alsa_available = 1u;
        if (alsa.snd_device_name_hint && alsa.snd_device_name_get_hint && alsa.snd_device_name_free_hint) {
            void** hints = NULL;
            if (alsa.snd_device_name_hint(-1, "pcm", &hints) == 0 && hints) {
                for (void** p = hints; *p && out_list->device_count < PHX_AUDIO_MAX_DEVICES - 1u; ++p) {
                    char* name = alsa.snd_device_name_get_hint(*p, "NAME");
                    char* desc = alsa.snd_device_name_get_hint(*p, "DESC");
                    if (name && strcmp(name, "null") != 0 &&
                        (strcmp(name, "default") == 0 || strncmp(name, "hw:", 3) == 0 ||
                         strncmp(name, "plughw:", 7) == 0 || strcmp(name, "pipewire") == 0)) {
                        PhxAudioDeviceInfo* d = &out_list->devices[out_list->device_count++];
                        d->backend_id = PHX_AUDIO_BACKEND_ALSA;
                        d->is_default = (strcmp(name, "default") == 0 && !out_list->pipewire_available) ? 1u : 0u;
                        d->supports_playback = 1u;
                        d->supports_capture = 1u;
                        d->default_sample_rate = 48000u;
                        d->max_channels = 8u;
                        phx_audio_str_copy(d->id, sizeof(d->id), name);
                        if (desc) {
                            char* nl = strchr(desc, '\n');
                            if (nl) *nl = '\0';
                            phx_audio_str_copy(d->name, sizeof(d->name), desc);
                        } else {
                            phx_audio_str_copy(d->name, sizeof(d->name), name);
                        }
                    }
                    free(name);
                    free(desc);
                }
                alsa.snd_device_name_free_hint(hints);
            }
        }
        dlclose(alsa.lib);
    }
#endif

    if (out_list->device_count < PHX_AUDIO_MAX_DEVICES) {
        PhxAudioDeviceInfo* d = &out_list->devices[out_list->device_count++];
        d->backend_id = PHX_AUDIO_BACKEND_NULL;
        d->is_default = (out_list->device_count == 1u) ? 1u : 0u;
        d->supports_playback = 1u;
        d->supports_capture = 1u;
        d->default_sample_rate = 48000u;
        d->max_channels = 8u;
        phx_audio_str_copy(d->id, sizeof(d->id), "null:offline");
        phx_audio_str_copy(d->name, sizeof(d->name), "Phoenix Null/Offline Deterministic Audio Backend");
    }
    return PHX_AUDIO_OK;
}
