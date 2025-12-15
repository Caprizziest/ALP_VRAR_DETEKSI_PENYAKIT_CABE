using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;
using TMPro;
using UnityEngine.XR.ARFoundation;
using UnityEngine.XR.ARSubsystems;
using Unity.InferenceEngine;

public sealed class ARClassifier : MonoBehaviour
{
    /* ==============================
     * INSPECTOR FIELDS
     * ============================== */

    [Header("Model")]
    public ModelAsset modelAsset;
    public TextAsset classesAsset;

    [Header("Inference")]
    [SerializeField] float inferenceIntervalSeconds = 0.2f;
    [SerializeField, Range(0, 1)] float scoreThreshold = 0.25f;
    [SerializeField, Range(0, 1)] float iouThreshold = 0.45f;

    [Header("UI")]
    public RawImage cameraPreview;
    public TextMeshProUGUI statusText;
    public Texture2D borderTexture;
    public Font labelFont;

    /* ==============================
     * CONSTANTS
     * ============================== */

    private const int INPUT_SIZE = 640;
    private const BackendType BACKEND = BackendType.GPUCompute;

    /* ==============================
     * RUNTIME STATE
     * ============================== */

    private ARCameraManager cameraManager;
    private Worker worker;
    private RenderTexture inputRT;
    private Texture2D cpuTexture;
    private Sprite borderSprite;

    private string[] labels;
    private float lastInferenceTime;

    private readonly List<GameObject> boxPool = new();

    /* ==============================
     * UNITY LIFECYCLE
     * ============================== */

    void Start()
    {
        cameraManager = GetComponent<ARCameraManager>();
        if (cameraManager == null)
            throw new MissingComponentException("ARCameraManager required.");

        labels = classesAsset != null
            ? classesAsset.text.Split('\n', StringSplitOptions.RemoveEmptyEntries)
            : throw new Exception("classes.txt is missing.");

        inputRT = new RenderTexture(INPUT_SIZE, INPUT_SIZE, 0, RenderTextureFormat.ARGB32);
        borderSprite = Sprite.Create(
            borderTexture,
            new Rect(0, 0, borderTexture.width, borderTexture.height),
            new Vector2(0.5f, 0.5f)
        );

        LoadModelWithNMS();

        if (statusText != null)
            statusText.text = "Model loaded. Scanning…";
    }

    void Update()
    {
        if (Time.time - lastInferenceTime < inferenceIntervalSeconds)
            return;

        if (!cameraManager.TryAcquireLatestCpuImage(out XRCpuImage image))
            return;

        lastInferenceTime = Time.time;

        try
        {
            UpdateCameraTexture(image);
            RunInference();
        }
        finally
        {
            image.Dispose();
        }
    }

    void OnDestroy()
    {
        worker?.Dispose();
        inputRT?.Release();
    }

    /* ==============================
     * MODEL LOADING
     * ============================== */

    void LoadModelWithNMS()
    {
        var baseModel = ModelLoader.Load(modelAsset);
        var graph = new FunctionalGraph();
        var inputs = graph.AddInputs(baseModel);

        var output = Functional.Forward(baseModel, inputs)[0];

        // boxes: (N,4) center format
        var boxCenters = output[0, 0..4, ..].Transpose(0, 1);

        // scores: (C,N)
        var classScores = output[0, 4.., ..];
        var scores = Functional.ReduceMax(classScores, 0);
        var classIds = Functional.ArgMax(classScores, 0);

        // convert center → corners
        var corners = Functional.Stack(new[]
        {
            boxCenters[..,0] - boxCenters[..,2] * 0.5f,
            boxCenters[..,1] - boxCenters[..,3] * 0.5f,
            boxCenters[..,0] + boxCenters[..,2] * 0.5f,
            boxCenters[..,1] + boxCenters[..,3] * 0.5f,
        }, 1);

        var keep = Functional.NMS(corners, scores, iouThreshold, scoreThreshold);

        var finalBoxes = Functional.IndexSelect(corners, 0, keep);
        var finalLabels = Functional.IndexSelect(classIds, 0, keep);

        var compiled = graph.Compile(finalBoxes, finalLabels);
        worker = new Worker(compiled, BACKEND);
    }

    /* ==============================
     * CAMERA HANDLING
     * ============================== */

    void UpdateCameraTexture(XRCpuImage image)
    {
        if (cpuTexture == null || cpuTexture.width != image.width || cpuTexture.height != image.height)
            cpuTexture = new Texture2D(image.width, image.height, TextureFormat.RGBA32, false);

        var conversion = new XRCpuImage.ConversionParams
        {
            inputRect = new RectInt(0, 0, image.width, image.height),
            outputDimensions = new Vector2Int(image.width, image.height),
            outputFormat = TextureFormat.RGBA32,
            transformation = XRCpuImage.Transformation.None
        };

        image.Convert(conversion, cpuTexture.GetRawTextureData<byte>());
        cpuTexture.Apply();

        Graphics.Blit(cpuTexture, inputRT);
        if (cameraPreview != null)
            cameraPreview.texture = inputRT;
    }

    /* ==============================
     * INFERENCE
     * ============================== */

    void RunInference()
    {
        ClearBoxes();

        using var input = new Tensor<float>(new TensorShape(1, 3, INPUT_SIZE, INPUT_SIZE));
        TextureConverter.ToTensor(inputRT, input, default);

        worker.Schedule(input);

        using var boxes = worker.PeekOutput("output_0").ReadbackAndClone() as Tensor<float>;
        using var labelsOut = worker.PeekOutput("output_1").ReadbackAndClone() as Tensor<int>;

        int count = boxes.shape[0];
        if (statusText != null)
            statusText.text = count == 0 ? "No detection" : $"Detected {count} object(s)";

        RectTransform canvasRT = statusText.canvas.GetComponent<RectTransform>();
        Vector2 canvasSize = canvasRT.sizeDelta;

        for (int i = 0; i < count; i++)
        {
            float x1 = boxes[i, 0] * canvasSize.x;
            float y1 = boxes[i, 1] * canvasSize.y;
            float x2 = boxes[i, 2] * canvasSize.x;
            float y2 = boxes[i, 3] * canvasSize.y;

            DrawBox(
                i,
                new Rect(x1, y1, x2 - x1, y2 - y1),
                labels[labelsOut[i]]
            );
        }
    }

    /* ==============================
     * UI BOXES
     * ============================== */

    void DrawBox(int index, Rect rect, string label)
    {
        GameObject box = index < boxPool.Count ? boxPool[index] : CreateBox();
        box.SetActive(true);

        RectTransform rt = box.GetComponent<RectTransform>();
        rt.anchoredPosition = new Vector2(rect.x + rect.width / 2f, rect.y + rect.height / 2f);
        rt.sizeDelta = new Vector2(rect.width, rect.height);

        box.GetComponentInChildren<Text>().text = label;
    }

    GameObject CreateBox()
    {
        var go = new GameObject("DetectionBox");
        go.transform.SetParent(statusText.canvas.transform, false);

        var img = go.AddComponent<Image>();
        img.sprite = borderSprite;
        img.type = Image.Type.Sliced;
        img.color = Color.green;

        var textGO = new GameObject("Label");
        textGO.transform.SetParent(go.transform, false);

        var txt = textGO.AddComponent<Text>();
        txt.font = labelFont;
        txt.color = Color.white;
        txt.alignment = TextAnchor.UpperLeft;

        var rt = textGO.GetComponent<RectTransform>();
        rt.anchorMin = Vector2.zero;
        rt.anchorMax = Vector2.one;
        rt.offsetMin = new Vector2(4, 4);
        rt.offsetMax = new Vector2(-4, -4);

        boxPool.Add(go);
        return go;
    }

    void ClearBoxes()
    {
        foreach (var box in boxPool)
            box.SetActive(false);
    }
}
