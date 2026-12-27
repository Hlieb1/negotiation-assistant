package ua.diploma.negotiation.data

import android.content.Context
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map
import ua.diploma.negotiation.net.Brief
import ua.diploma.negotiation.net.Mode

data class AppSettings(
    val host: String = "192.168.0.100",
    val port: Int = 8000,
    val mode: Mode = Mode.FUZZY,
    val backCamera: Boolean = true,
    val sendFps: Int = 4,
    val brief: Brief = Brief(),
) {
    val url: String get() = "ws://${host.trim()}:$port/ws"
}

private val Context.dataStore by preferencesDataStore(name = "settings")

class SettingsStore(private val context: Context) {
    val settings: Flow<AppSettings> = context.dataStore.data.map { prefs ->
        val defaults = AppSettings()
        AppSettings(
            host = prefs[HOST] ?: defaults.host,
            port = prefs[PORT] ?: defaults.port,
            mode = Mode.entries.firstOrNull { it.wire == prefs[MODE] } ?: defaults.mode,
            backCamera = prefs[BACK_CAMERA] ?: defaults.backCamera,
            sendFps = prefs[SEND_FPS] ?: defaults.sendFps,
            brief = Brief(
                context = prefs[CONTEXT].orEmpty(),
                goal = prefs[GOAL].orEmpty(),
                concessions = prefs[CONCESSIONS].orEmpty(),
                redLine = prefs[RED_LINE].orEmpty(),
            ),
        )
    }

    suspend fun save(settings: AppSettings) {
        context.dataStore.edit { prefs ->
            prefs[HOST] = settings.host.trim()
            prefs[PORT] = settings.port
            prefs[MODE] = settings.mode.wire
            prefs[BACK_CAMERA] = settings.backCamera
            prefs[SEND_FPS] = settings.sendFps
            prefs[CONTEXT] = settings.brief.context
            prefs[GOAL] = settings.brief.goal
            prefs[CONCESSIONS] = settings.brief.concessions
            prefs[RED_LINE] = settings.brief.redLine
        }
    }

    private companion object {
        val HOST = stringPreferencesKey("host")
        val PORT = intPreferencesKey("port")
        val MODE = stringPreferencesKey("mode")
        val BACK_CAMERA = booleanPreferencesKey("back_camera")
        val SEND_FPS = intPreferencesKey("send_fps")
        val CONTEXT = stringPreferencesKey("context")
        val GOAL = stringPreferencesKey("goal")
        val CONCESSIONS = stringPreferencesKey("concessions")
        val RED_LINE = stringPreferencesKey("red_line")
    }
}
