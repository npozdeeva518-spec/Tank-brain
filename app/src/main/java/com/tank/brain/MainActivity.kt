package com.tank.brain

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.*
import android.hardware.usb.UsbManager
import android.os.Bundle
import android.os.SystemClock
import android.util.AttributeSet
import android.util.Size
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.hoho.android.usbserial.driver.UsbSerialPort
import com.hoho.android.usbserial.driver.UsbSerialProber
import org.tensorflow.lite.Interpreter
import java.io.ByteArrayOutputStream
import java.net.ServerSocket
import java.net.Socket
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.min

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var overlayView: OverlayView
    private lateinit var statusLabel: TextView
    private var tflite: Interpreter? = null
    private var usbPort: UsbSerialPort? = null
    private var boundCamera: androidx.camera.core.Camera? = null
    private val cameraExecutor = Executors.newSingleThreadExecutor()

    private var torchEnabled = false
    private var autoCatMode = false
    private var lastCatX = 0.5f
    private var lastCatSeenMs = 0L
    private var outShape = intArrayOf()

    @Volatile private var latestJpeg: ByteArray? = null
    @Volatile private var latestDetections: List<YoloBox> = emptyList()
    private var serverSocket: ServerSocket? = null

    data class YoloBox(val rect: RectF, val clsId: Int, val label: String, val score: Float)

    private val cocoClasses = arrayOf(
        "Человек", "Велосипед", "Машина", "Мотоцикл", "Самолет", "Автобус", "Поезд", "Грузовик", "Лодка", "Светофор",
        "Гидрант", "Знак Стоп", "Паркомат", "Скамейка", "Птица", "КОТ!", "Собака", "Лошадь", "Овца", "Корова",
        "Слон", "Медведь", "Зебра", "Жираф", "Рюкзак", "Зонт", "Сумка", "Галстук", "Чемодан", "Фрисби",
        "Лыжи", "Сноуборд", "Мяч", "Воздушный змей", "Бейсбольная бита", "Перчатка", "Скейтборд", "Серф", "Ракетка", "Бутылка",
        "Бокал", "Кружка", "Вилка", "Нож", "Ложка", "Миска", "Банан", "Яблоко", "Сэндвич", "Апельсин",
        "Брокколи", "Морковь", "Хот-дог", "Пицца", "Пончик", "Торт", "Стул", "Диван", "Цветок", "Кровать",
        "Стол", "Туалет", "Телевизор", "Ноутбук", "Мышка", "Пульт", "Клавиатура", "Смартфон", "Микроволновка", "Духовка",
        "Тостер", "Раковина", "Холодильник", "Книга", "Часы", "Ваза", "Ножницы", "Игрушка", "Фен", "Зубная щетка"
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        val root = FrameLayout(this)
        previewView = PreviewView(this).apply { scaleType = PreviewView.ScaleType.FIT_CENTER }
        overlayView = OverlayView(this, null)
        root.addView(previewView)
        root.addView(overlayView)

        statusLabel = TextView(this).apply {
            text = "ИИ: инициализация..."
            setTextColor(Color.GREEN)
            setBackgroundColor(Color.argb(170, 0, 0, 0))
            setPadding(16, 8, 16, 8)
            textSize = 14f
        }
        root.addView(statusLabel, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.TOP or Gravity.START
        ))

        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            setBackgroundColor(Color.argb(175, 0, 0, 0))
            setPadding(20, 10, 20, 10)
        }

        val btnTorch = Button(this).apply {
            text = "СВЕТ: ВЫКЛ"
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.DKGRAY)
        }
        val btnAuto = Button(this).apply {
            text = "ОХОТА КОТ: ВЫКЛ"
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.DKGRAY)
        }

        btnTorch.setOnClickListener {
            torchEnabled = !torchEnabled
            btnTorch.text = if (torchEnabled) "СВЕТ: ВКЛ" else "СВЕТ: ВЫКЛ"
            btnTorch.setBackgroundColor(if (torchEnabled) Color.rgb(0, 140, 0) else Color.DKGRAY)
            boundCamera?.cameraControl?.enableTorch(torchEnabled)
            sendRawCmd(if (torchEnabled) "L:255\n" else "L:0\n")
        }

        btnAuto.setOnClickListener {
            autoCatMode = !autoCatMode
            btnAuto.text = if (autoCatMode) "ОХОТА КОТ: ВКЛ" else "ОХОТА КОТ: ВЫКЛ"
            btnAuto.setBackgroundColor(if (autoCatMode) Color.rgb(190, 90, 0) else Color.DKGRAY)
            if (!autoCatMode) sendRawCmd("M:0,0\n")
        }

        bar.addView(btnTorch)
        bar.addView(btnAuto)
        val params = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
        ).apply { bottomMargin = 20 }

        root.addView(bar, params)
        setContentView(root)

        setupYolo()
        connectUsbSerial()
        startWebServer()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), 101)
        }
    }
    private fun setStatus(msg: String) {
        runOnUiThread { statusLabel.text = msg }
    }

    private fun sendRawCmd(cmd: String) {
        try { usbPort?.write(cmd.toByteArray(), 10) } catch (_: Exception) {}
    }

    private fun connectUsbSerial() {
        try {
            val manager = getSystemService(Context.USB_SERVICE) as UsbManager
            val drivers = UsbSerialProber.getDefaultProber().findAllDrivers(manager)
            if (drivers.isNotEmpty()) {
                val connection = manager.openDevice(drivers[0].device) ?: return
                usbPort = drivers[0].ports[0].apply {
                    open(connection)
                    setParameters(115200, 8, UsbSerialPort.STOPBITS_1, UsbSerialPort.PARITY_NONE)
                }
            }
        } catch (_: Exception) {}
    }

        private var inSize = 320
    private var isInt8Input = false
    private var inScale = 1f
    private var inZeroPoint = 0
    private var isInt8Output = false
    private var outScale = 1f
    private var outZeroPoint = 0

        private var inSize = 320
    private var isNchw = false
    private var isInt8Input = false
    private var inScale = 1f
    private var inZeroPoint = 0
    private var isInt8Output = false
    private var outScale = 1f
    private var outZeroPoint = 0

    private fun setupYolo() {
        try {
            val bytes = assets.open("yolov8n.tflite").readBytes()
            val buf = ByteBuffer.allocateDirect(bytes.size).apply {
                order(ByteOrder.nativeOrder())
                put(bytes)
                rewind()
            }
            val opts = Interpreter.Options().apply {
                setNumThreads(4)
                setUseXNNPACK(true)
            }
            val interp = Interpreter(buf, opts)
            val inTensor = interp.getInputTensor(0)
            val outTensor = interp.getOutputTensor(0)
            val inShape = inTensor.shape() // [1, 3, 320, 320] или [1, 320, 320, 3]
            isNchw = (inShape.size == 4 && inShape[1] == 3)
            inSize = if (isNchw) inShape[2] else inShape[1]
            isInt8Input = (inTensor.dataType() != org.tensorflow.lite.DataType.FLOAT32)
            inScale = inTensor.quantizationParams().scale
            inZeroPoint = inTensor.quantizationParams().zeroPoint

            outShape = outTensor.shape()
            isInt8Output = (outTensor.dataType() != org.tensorflow.lite.DataType.FLOAT32)
            outScale = outTensor.quantizationParams().scale
            outZeroPoint = outTensor.quantizationParams().zeroPoint

            tflite = interp
            setStatus("YOLO OK ${inShape.contentToString()} -> ${outShape.contentToString()}")
        } catch (e: Exception) {
            setStatus("ERR: ${e.javaClass.simpleName}: ${e.message}")
        }
    }

    private fun runYolo(srcBmp: Bitmap): List<YoloBox> {
        val interpreter = tflite ?: return emptyList()
        if (outShape.size != 3) return emptyList()
        try {
            val t0 = SystemClock.uptimeMillis()
            val resized = Bitmap.createScaledBitmap(srcBmp, inSize, inSize, true)
            val pixels = IntArray(inSize * inSize)
            resized.getPixels(pixels, 0, inSize, 0, 0, inSize, inSize)

            val bytesPerChannel = if (isInt8Input) 1 else 4
            val inputBuf = ByteBuffer.allocateDirect(1 * inSize * inSize * 3 * bytesPerChannel).apply {
                order(ByteOrder.nativeOrder())
            }

            fun putChan(v: Float) {
                if (isInt8Input) {
                    inputBuf.put(((v / inScale) + inZeroPoint).toInt().toByte())
                } else {
                    inputBuf.putFloat(v)
                }
            }

            if (isNchw) {
                for (px in pixels) putChan(((px shr 16) and 0xFF) / 255.0f)
                for (px in pixels) putChan(((px shr 8) and 0xFF) / 255.0f)
                for (px in pixels) putChan((px and 0xFF) / 255.0f)
            } else {
                for (px in pixels) {
                    putChan(((px shr 16) and 0xFF) / 255.0f)
                    putChan(((px shr 8) and 0xFF) / 255.0f)
                    putChan((px and 0xFF) / 255.0f)
                }
            }
            inputBuf.rewind()

            val d1 = outShape[1]
            val d2 = outShape[2]
            val outBytes = if (isInt8Output) 1 else 4
            val outputBuf = ByteBuffer.allocateDirect(1 * d1 * d2 * outBytes).apply {
                order(ByteOrder.nativeOrder())
            }

            (interpreter as Interpreter).run(inputBuf, outputBuf)
            outputBuf.rewind()

            val flat = FloatArray(d1 * d2)
            for (k in flat.indices) {
                flat[k] = if (isInt8Output) {
                    (outputBuf.get().toInt() - outZeroPoint) * outScale
                } else {
                    outputBuf.float
                }
            }

            fun getVal(i: Int, j: Int): Float = flat[i * d2 + j]

            val candidates = mutableListOf<YoloBox>()
            val wScale = srcBmp.width.toFloat()
            val hScale = srcBmp.height.toFloat()
            var topPeak = 0f

            if (d2 == 6) {
                for (i in 0 until d1) {
                    val score = getVal(i, 4)
                    if (score > topPeak) topPeak = score
                    if (score < 0.35f) continue
                    val clsId = getVal(i, 5).toInt()
                    val x1 = getVal(i, 0); val y1 = getVal(i, 1)
                    val x2 = getVal(i, 2); val y2 = getVal(i, 3)
                    val norm = if (x2 <= 2.0f && y2 <= 2.0f) 1.0f else 1.0f / inSize.toFloat()
                    val rect = RectF(x1 * norm * wScale, y1 * norm * hScale, x2 * norm * wScale, y2 * norm * hScale)
                    val name = cocoClasses.getOrElse(clsId) { "Obj" }
                    candidates.add(YoloBox(rect, clsId, "$name ${(score * 100).toInt()}%", score))
                }
            } else {
                val transposed = (d1 > d2)
                val anchors = if (transposed) d1 else d2
                val channels = if (transposed) d2 else d1
                val numClasses = channels - 4

                for (i in 0 until anchors) {
                    var maxScore = 0.35f
                    var bestCls = -1
                    for (c in 0 until numClasses) {
                        val s = if (transposed) getVal(i, 4 + c) else getVal(4 + c, i)
                        if (s > topPeak) topPeak = s
                        if (s > maxScore) { maxScore = s; bestCls = c }
                    }
                    if (bestCls != -1) {
                        val rawCx = if (transposed) getVal(i, 0) else getVal(0, i)
                        val rawCy = if (transposed) getVal(i, 1) else getVal(1, i)
                        val rawBw = if (transposed) getVal(i, 2) else getVal(2, i)
                        val rawBh = if (transposed) getVal(i, 3) else getVal(3, i)
                        val norm = if (rawBw <= 2.0f && rawBh <= 2.0f) 1.0f else 1.0f / inSize.toFloat()
                        val cx = rawCx * norm * wScale; val cy = rawCy * norm * hScale
                        val bw = rawBw * norm * wScale; val bh = rawBh * norm * hScale
                        val rect = RectF(cx - bw / 2f, cy - bh / 2f, cx + bw / 2f, cy + bh / 2f)
                        val name = cocoClasses.getOrElse(bestCls) { "Obj" }
                        candidates.add(YoloBox(rect, bestCls, "$name ${(maxScore * 100).toInt()}%", maxScore))
                    }
                }
            }

            val finalBoxes = if (d2 == 6) candidates else applyNms(candidates, 0.45f)
            val dt = (SystemClock.uptimeMillis() - t0).coerceAtLeast(1)
            setStatus("YOLO: ${1000 / dt} FPS | Объектов: ${finalBoxes.size} | пик ${(topPeak * 100).toInt()}%")
            return finalBoxes
        } catch (e: Exception) {
            setStatus("ERR RUN: ${e.javaClass.simpleName}: ${e.message}")
            return emptyList()
        }
    }


    private fun applyNms(boxes: List<YoloBox>, iouThresh: Float): List<YoloBox> {
        val sorted = boxes.sortedByDescending { it.score }
        val result = mutableListOf<YoloBox>()
        for (b in sorted) {
            var keep = true
            for (kept in result) {
                if (b.clsId == kept.clsId && calcIou(b.rect, kept.rect) > iouThresh) {
                    keep = false
                    break
                }
            }
            if (keep) result.add(b)
            if (result.size >= 10) break
        }
        return result
    }

    private fun calcIou(a: RectF, b: RectF): Float {
        val interL = max(a.left, b.left)
        val interT = max(a.top, b.top)
        val interR = min(a.right, b.right)
        val interB = min(a.bottom, b.bottom)
        val interArea = max(0f, interR - interL) * max(0f, interB - interT)
        val unionArea = a.width() * a.height() + b.width() * b.height() - interArea
        return if (unionArea <= 0f) 0f else interArea / unionArea
    }

    private fun trackCatWithMemory(boxes: List<YoloBox>, imgWidth: Int, imgHeight: Int) {
        val now = SystemClock.uptimeMillis()
        val cat = boxes.filter { it.clsId == 15 && it.rect.height() < imgHeight * 0.78f }
            .maxByOrNull { it.score }

        if (cat != null) {
            val cx = cat.rect.centerX() / imgWidth.toFloat()
            val boxW = cat.rect.width() / imgWidth.toFloat()
            lastCatX = cx
            lastCatSeenMs = now
            val err = (cx - 0.5f) * 2f
            val forward = if (boxW < 0.34f) 155 else 0
            val left = (forward + err * 120).toInt().coerceIn(-255, 255)
            val right = (forward - err * 120).toInt().coerceIn(-255, 255)
            sendRawCmd("M:$left,$right\n")
        } else {
            val lostTime = now - lastCatSeenMs
            if (lostTime < 2800L && lastCatSeenMs > 0L) {
                val turn = if (lastCatX < 0.5f) -135 else 135
                sendRawCmd("M:$turn,${-turn}\n")
            } else {
                sendRawCmd("M:0,0\n")
            }
        }
    }
    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            val preview = Preview.Builder().build().also { it.setSurfaceProvider(previewView.surfaceProvider) }
            val analyzer = ImageAnalysis.Builder()
                .setTargetResolution(Size(800, 600))
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()

            analyzer.setAnalyzer(cameraExecutor) { imageProxy ->
                val bitmap = Bitmap.createBitmap(imageProxy.width, imageProxy.height, Bitmap.Config.ARGB_8888)
                imageProxy.planes[0].buffer.rewind()
                bitmap.copyPixelsFromBuffer(imageProxy.planes[0].buffer)

                val matrix = Matrix().apply { postRotate(imageProxy.imageInfo.rotationDegrees.toFloat()) }
                val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)

                val detections = runYolo(rotated)
                latestDetections = detections
                overlayView.updateBoxes(detections, rotated.width, rotated.height)
                if (autoCatMode) trackCatWithMemory(detections, rotated.width, rotated.height)

                val streamBmp = rotated.copy(Bitmap.Config.ARGB_8888, true)
                val c = Canvas(streamBmp)
                val p = Paint().apply { color = Color.GREEN; style = Paint.Style.STROKE; strokeWidth = 4f }
                val tp = Paint().apply { color = Color.GREEN; textSize = 26f; typeface = Typeface.DEFAULT_BOLD }
                for (b in detections) {
                    p.color = if (b.clsId == 15) Color.YELLOW else Color.GREEN
                    tp.color = p.color
                    c.drawRect(b.rect, p)
                    c.drawText(b.label, b.rect.left, (b.rect.top - 6f).coerceAtLeast(24f), tp)
                }
                val baos = ByteArrayOutputStream()
                streamBmp.compress(Bitmap.CompressFormat.JPEG, 70, baos)
                latestJpeg = baos.toByteArray()

                imageProxy.close()
            }

            cameraProvider.unbindAll()
            val camera = cameraProvider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analyzer)
            boundCamera = camera
            val minZoom = camera.cameraInfo.zoomState.value?.minZoomRatio ?: 0.6f
            camera.cameraControl.setZoomRatio(minZoom)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun startWebServer() {
        Thread {
            try {
                serverSocket = ServerSocket(8080)
                while (!isFinishing) {
                    val client = serverSocket?.accept() ?: break
                    Thread { handleClient(client) }.start()
                }
            } catch (_: Exception) {}
        }.start()
    }

    private fun handleClient(client: Socket) {
        try {
            val inp = client.getInputStream().bufferedReader()
            val req = inp.readLine() ?: return
            val out = client.getOutputStream()

            if (req.startsWith("GET /video")) {
                out.write("HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n".toByteArray())
                while (!client.isClosed && !isFinishing) {
                    val jpg = latestJpeg
                    if (jpg != null) {
                        val hdr = "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ${jpg.size}\r\n\r\n"
                        out.write(hdr.toByteArray())
                        out.write(jpg)
                        out.write("\r\n".toByteArray())
                        out.flush()
                    }
                    Thread.sleep(30)
                }
            } else if (req.startsWith("GET /cmd?")) {
                val q = req.substringAfter("GET /cmd?").substringBefore(" ")
                if (q.startsWith("m=")) {
                    autoCatMode = false
                    sendRawCmd("M:${q.substringAfter("m=")}\n")
                } else if (q == "auto=1") {
                    autoCatMode = !autoCatMode
                    if (!autoCatMode) sendRawCmd("M:0,0\n")
                } else if (q == "light=1") {
                    torchEnabled = !torchEnabled
                    runOnUiThread { boundCamera?.cameraControl?.enableTorch(torchEnabled) }
                    sendRawCmd(if (torchEnabled) "L:255\n" else "L:0\n")
                }
                out.write("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK".toByteArray())
                out.flush()
                client.close()
            } else {
                val html = """
                    <html><head><meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
                    <style>body{margin:0;background:#111;color:#0f0;font-family:sans-serif;text-align:center}
                    img{width:100%;max-height:62vh;object-fit:contain;background:#000}
                    .grid{display:flex;justify-content:space-around;padding:6px}
                    button{width:28%;height:52px;font-size:16px;font-weight:bold;background:#222;color:#0f0;border:2px solid #0f0;border-radius:8px}
                    button:active{background:#0f0;color:#000}</style></head><body>
                    <img src="/video">
                    <div class="grid">
                      <button ontouchstart="c('m=-160,160')" ontouchend="c('m=0,0')">ВЛЕВО</button>
                      <button ontouchstart="c('m=180,180')" ontouchend="c('m=0,0')">ВПЕРЕД</button>
                      <button ontouchstart="c('m=160,-160')" ontouchend="c('m=0,0')">ВПРАВО</button>
                    </div>
                    <div class="grid">
                      <button onclick="c('auto=1')">ОХОТА КОТ</button>
                      <button ontouchstart="c('m=-160,-160')" ontouchend="c('m=0,0')">НАЗАД</button>
                      <button onclick="c('light=1')">СВЕТ</button>
                    </div>
                    <script>function c(p){var x=new XMLHttpRequest();x.open('GET','/cmd?'+p,true);x.send();}</script>
                    </body></html>
                """.trimIndent().toByteArray(Charsets.UTF_8)
                out.write("HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: ${html.size}\r\n\r\n".toByteArray())
                out.write(html)
                out.flush()
                client.close()
            }
        } catch (_: Exception) {}
    }

    override fun onDestroy() {
        super.onDestroy()
        try { serverSocket?.close() } catch (_: Exception) {}
        cameraExecutor.shutdown()
        tflite?.close()
        try { usbPort?.close() } catch (_: Exception) {}
    }
}

class OverlayView(context: Context, attrs: AttributeSet?) : View(context, attrs) {
    private var boxes: List<MainActivity.YoloBox> = emptyList()
    private var imgW = 1
    private var imgH = 1

    private val boxPaint = Paint().apply { color = Color.GREEN; style = Paint.Style.STROKE; strokeWidth = 5f }
    private val textBgPaint = Paint().apply { color = Color.argb(180, 0, 0, 0); style = Paint.Style.FILL }
    private val textPaint = Paint().apply { color = Color.GREEN; textSize = 36f; typeface = Typeface.DEFAULT_BOLD }

    fun updateBoxes(list: List<MainActivity.YoloBox>, w: Int, h: Int) {
        boxes = list
        imgW = w
        imgH = h
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val scale = minOf(width.toFloat() / imgW, height.toFloat() / imgH)
        val offsetX = (width - imgW * scale) / 2f
        val offsetY = (height - imgH * scale) / 2f

        for (b in boxes) {
            val rect = RectF(
                offsetX + b.rect.left * scale,
                offsetY + b.rect.top * scale,
                offsetX + b.rect.right * scale,
                offsetY + b.rect.bottom * scale
            )
            boxPaint.color = if (b.clsId == 15) Color.YELLOW else Color.GREEN
            textPaint.color = boxPaint.color
            canvas.drawRect(rect, boxPaint)
            val tw = textPaint.measureText(b.label)
            canvas.drawRect(rect.left, rect.top - 44f, rect.left + tw + 14f, rect.top, textBgPaint)
            canvas.drawText(b.label, rect.left + 6f, rect.top - 10f, textPaint)
        }
    }
}
