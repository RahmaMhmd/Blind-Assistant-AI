package com.blindassistant.benchmark

import android.graphics.Color
import android.graphics.Typeface
import android.os.Bundle
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale

class MainActivity : AppCompatActivity() {
    private val scope = CoroutineScope(Dispatchers.Main + Job())
    private lateinit var outputView: TextView
    private lateinit var runBtn: Button
    private lateinit var sustainedBtn: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val cfg = ConfigLoader.load(this)
        val found = OnnxRunner.availableCount(this, cfg.onnxModels)
        val tflFound = LiteRtRunner.availableCount(this, cfg.tfliteModels)
        val header = TextView(this).apply {
            text = "Blind Assistant AI Benchmark"
            textSize = 20f
            setTypeface(null, Typeface.BOLD)
            setTextColor(Color.BLACK)
        }
        runBtn = Button(this).apply { text = "Run Phone Benchmark (3x + Delegates)" }
        sustainedBtn = Button(this).apply { text = "Run 5-Min Sustained Thermal Test" }
        outputView = TextView(this).apply {
            text = "Ready with $found/${cfg.onnxModels.size} ONNX and $tflFound/${cfg.tfliteModels.size} LiteRT models (min battery ${cfg.minBatteryPct}%)"
            textSize = 14f
            setTextColor(Color.DKGRAY)
            setPadding(0, 24, 0, 24)
        }
        val scroll = ScrollView(this).apply { addView(outputView) }
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.WHITE)
            addView(header)
            addView(runBtn)
            addView(sustainedBtn)
            addView(scroll)
        }
        ViewCompat.setOnApplyWindowInsetsListener(root) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            v.setPadding(bars.left + 40, bars.top + 32, bars.right + 40, bars.bottom + 32)
            insets
        }
        setContentView(root)
        runBtn.setOnClickListener { startBenchmark(sustainedOnly = false) }
        sustainedBtn.setOnClickListener { startBenchmark(sustainedOnly = true) }
        if (intent.getBooleanExtra("autorun", false)) {
            startBenchmark(sustainedOnly = intent.getBooleanExtra("sustained", false))
        }
    }

    private fun startBenchmark(sustainedOnly: Boolean) {
        runBtn.isEnabled = false
        sustainedBtn.isEnabled = false
        scope.launch {
            val summary = withContext(Dispatchers.Default) {
                BenchmarkSuite.execute(this@MainActivity, sustainedOnly = sustainedOnly) { msg ->
                    withContext(Dispatchers.Main) { outputView.text = msg }
                }
            }
            outputView.text = summary
            runBtn.isEnabled = true
            sustainedBtn.isEnabled = true
        }
    }

    companion object {
        fun formatLine(r: ModelBenchmarkResult): String {
            val s = r.stats ?: return "${r.name} [${r.delegate}] ${r.status} ${r.detail}"
            val acc = r.correctRate?.let { String.format(Locale.US, " acc %.1f%%", it * 100.0) } ?: ""
            val rep = r.repeatStats?.let { String.format(Locale.US, " spread %.1fms", it.spreadMs) } ?: ""
            return String.format(
                Locale.US,
                "%s [%s] median %.1f ms p95 %.1f ms%s%s ram %.2f MB temp %.1f C",
                r.name, r.delegate, s.medianMs, s.p95Ms, rep, acc, r.memDeltaMb, r.tempAfterC
            )
        }
    }
}
