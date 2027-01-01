
const imageInput = document.getElementById("imageInput");
const preview = document.getElementById("preview");
const predictBtn = document.getElementById("predictBtn");
const result = document.getElementById("result");

imageInput.addEventListener("change", function () {
    const file = this.files[0];

    result.innerHTML = "";

    if (!file) {
        preview.style.display = "none";
        return;
    }

    if (!["image/jpeg", "image/png"].includes(file.type)) {
        alert("Please select a JPG or PNG image.");
        this.value = "";
        preview.style.display = "none";
        return;
    }

    preview.src = URL.createObjectURL(file);
    preview.style.display = "block";
});

predictBtn.addEventListener("click", async function () {
    const file = imageInput.files[0];

    if (!file) {
        alert("Please select an MRI image first.");
        return;
    }

    const formData = new FormData();
    formData.append("file", file);

    predictBtn.disabled = true;
    predictBtn.textContent = "Processing...";
    result.textContent = "Please wait, image is being analyzed.";

    try {
        const response = await fetch(
           "https://brain-tumor-detection-production-6a0094a1.up.railway.app/predict",
            {
                method: "POST",
                body: formData
            }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
        }

        result.innerHTML = `
            <h3>Prediction Result</h3>
            <p><strong>Class:</strong> ${data.predicted_class}</p>
            <p><strong>Model Score:</strong> ${data.confidence}%</p>
            <p>${data.message}</p>
        `;

    } catch (error) {
        result.textContent = "Error: " + error.message;
    } finally {
        predictBtn.disabled = false;
        predictBtn.textContent = "Predict Image";
    }
});
