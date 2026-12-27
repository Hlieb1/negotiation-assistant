package ua.diploma.negotiation.net

import org.json.JSONObject

enum class Mode(val wire: String, val label: String) {
    FUZZY("fuzzy", "А — нечітка логіка"),
    LLM("llm", "Б — мовна модель"),
    HYBRID("hybrid", "Гібрид"),
}

data class Brief(
    val context: String = "",
    val goal: String = "",
    val concessions: String = "",
    val redLine: String = "",
)

data class Hint(
    val id: Int,
    val draft: Boolean,
    val ts: Long,
    val state: String,
    val confidence: Double,
    val reply: String,
    val tone: String,
    val mode: String,
    val latencyMs: Long,
    val trigger: String,
    val heard: String,
    val strategy: String,
    val phraseEndTs: Long?,
)

sealed interface ServerMessage {
    data class HintMessage(val hint: Hint) : ServerMessage
    data class Status(val session: String, val mode: String, val sessionId: String, val voiceProfile: Boolean) :
        ServerMessage
    data class Enrolled(val ok: Boolean, val speechSeconds: Double, val detail: String) : ServerMessage
    data class Error(val detail: String) : ServerMessage
}

object Protocol {
    fun session(action: String, mode: Mode? = null, brief: Brief? = null): String = JSONObject()
        .put("type", "session")
        .put("action", action)
        .apply {
            if (mode != null) put("mode", mode.wire)
            if (brief != null) {
                put("context", brief.context.trim())
                put("goal", brief.goal.trim())
                put("concessions", brief.concessions.trim())
                put("red_line", brief.redLine.trim())
            }
        }
        .toString()

    fun videoFrame(ts: Long, jpegBase64: String): String = JSONObject()
        .put("type", "video_frame")
        .put("ts", ts)
        .put("jpeg_b64", jpegBase64)
        .toString()

    fun audioChunk(ts: Long, pcmBase64: String, sampleRate: Int): String = JSONObject()
        .put("type", "audio_chunk")
        .put("ts", ts)
        .put("pcm16_b64", pcmBase64)
        .put("sample_rate", sampleRate)
        .toString()

    fun enroll(ts: Long, pcmBase64: String, sampleRate: Int): String = JSONObject()
        .put("type", "enroll")
        .put("ts", ts)
        .put("pcm16_b64", pcmBase64)
        .put("sample_rate", sampleRate)
        .toString()

    fun hintShown(hintId: Int, draft: Boolean, shownTs: Long): String = JSONObject()
        .put("type", "hint_shown")
        .put("hint_id", hintId)
        .put("stage", if (draft) "draft" else "final")
        .put("ts", shownTs)
        .toString()

    fun parse(text: String): ServerMessage? = runCatching {
        val json = JSONObject(text)
        when (json.getString("type")) {
            "hint" -> ServerMessage.HintMessage(
                Hint(
                    id = json.getInt("hint_id"),
                    draft = json.optString("stage") == "draft",
                    ts = json.getLong("ts"),
                    state = json.getString("state"),
                    confidence = json.getDouble("confidence"),
                    reply = json.getString("reply"),
                    tone = json.getString("tone"),
                    mode = json.getString("mode"),
                    latencyMs = json.getLong("latency_ms"),
                    trigger = json.optString("trigger", "state"),
                    heard = json.optString("heard", ""),
                    strategy = json.optString("strategy", ""),
                    phraseEndTs = if (json.isNull("phrase_end_ts")) null else json.getLong("phrase_end_ts"),
                )
            )
            "status" -> ServerMessage.Status(
                json.getString("session"), json.getString("mode"), json.optString("session_id"),
                json.optBoolean("voice_profile", false),
            )
            "enrolled" -> ServerMessage.Enrolled(
                json.getBoolean("ok"), json.optDouble("speech_s", 0.0), json.optString("detail")
            )
            "error" -> ServerMessage.Error(json.getString("detail"))
            else -> null
        }
    }.getOrNull()
}
