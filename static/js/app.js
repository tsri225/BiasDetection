let latestGeneratedReport = null;

function showLoading(text = "Processing...") {
    const overlay = document.getElementById("loading-overlay");
    const loadingText = document.getElementById("loading-text");
    if (loadingText) loadingText.textContent = text;
    if (overlay) overlay.style.display = "grid";
}

function hideLoading() {
    const overlay = document.getElementById("loading-overlay");
    if (overlay) overlay.style.display = "none";
}

function showToast(message, type = "success") {
    const container = document.getElementById("toast-container");
    if (!container) return;

    const box = document.createElement("div");
    box.className = `toast ${type}`;
    box.innerHTML = `
        <i class="fas ${type === "error" ? "fa-circle-xmark" : "fa-circle-check"}"></i>
        <span>${message}</span>
    `;
    container.appendChild(box);
    setTimeout(() => box.remove(), 3200);
}

async function postJSON(url, payload) {
    const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
    });
    const data = await response.json();
    return { response, data };
}

function setupSigninForm() {
    const form = document.getElementById("signinForm");
    if (!form) return;

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        showLoading("Signing in...");
        try {
            const { response, data } = await postJSON("/api/auth/signin", {
                email: document.getElementById("signinEmail").value,
                password: document.getElementById("signinPassword").value
            });
            if (!response.ok) throw new Error(data.error || "Sign in failed");
            window.location.href = data.redirect;
        } catch (err) {
            const msg = document.getElementById("signinMessage");
            if (msg) msg.textContent = err.message;
            showToast(err.message, "error");
        } finally {
            hideLoading();
        }
    });
}

function setupSignupForm() {
    const form = document.getElementById("signupForm");
    if (!form) return;

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        showLoading("Creating account...");
        try {
            const { response, data } = await postJSON("/api/auth/signup", {
                name: document.getElementById("signupName").value,
                email: document.getElementById("signupEmail").value,
                password: document.getElementById("signupPassword").value
            });
            if (!response.ok) throw new Error(data.error || "Sign up failed");
            window.location.href = data.redirect;
        } catch (err) {
            const msg = document.getElementById("signupMessage");
            if (msg) msg.textContent = err.message;
            showToast(err.message, "error");
        } finally {
            hideLoading();
        }
    });
}

function setupUploadPage() {
    const fileInput = document.getElementById("file-input");
    const uploadArea = document.getElementById("upload-area");
    if (!fileInput || !uploadArea) return;

    uploadArea.addEventListener("dragover", (e) => {
        e.preventDefault();
        uploadArea.classList.add("dragover");
    });

    uploadArea.addEventListener("dragleave", () => {
        uploadArea.classList.remove("dragover");
    });

    uploadArea.addEventListener("drop", (e) => {
        e.preventDefault();
        uploadArea.classList.remove("dragover");
        const file = e.dataTransfer.files[0];
        if (file) {
            fileInput.files = e.dataTransfer.files;
            uploadDatasetAndRedirect();
        }
    });

    fileInput.addEventListener("change", uploadDatasetAndRedirect);
}

async function uploadDatasetAndRedirect() {
    const fileInput = document.getElementById("file-input");
    const file = fileInput?.files?.[0];

    if (!file) {
        showToast("Please select a CSV file", "error");
        return;
    }

    showLoading("Uploading dataset...");
    try {
        const formData = new FormData();
        formData.append("file", file);

        const response = await fetch("/api/upload", {
            method: "POST",
            body: formData
        });

        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Upload failed");

        showToast("Dataset uploaded successfully");
        setTimeout(() => {
            window.location.href = data.redirect;
        }, 650);
    } catch (err) {
        showToast(err.message, "error");
        hideLoading();
    }
}

async function saveConfigurationRedirect() {
    const target_column = document.getElementById("target-column").value;
    const demographic_columns = Array.from(document.querySelectorAll(".demo-check:checked")).map(el => el.value);

    showLoading("Saving configuration...");
    try {
        const { response, data } = await postJSON("/api/configure", {
            target_column,
            demographic_columns
        });

        if (!response.ok) throw new Error(data.error || "Configuration failed");

        showToast("Configuration saved");
        setTimeout(() => {
            window.location.href = data.redirect;
        }, 650);
    } catch (err) {
        showToast(err.message, "error");
        hideLoading();
    }
}

async function trainModelRedirect() {
    const model_type = document.getElementById("model-type").value;
    const test_size = parseFloat(document.getElementById("test-size").value);

    showLoading("Training model...");
    try {
        const { response, data } = await postJSON("/api/train", {
            model_type,
            test_size
        });

        if (!response.ok) throw new Error(data.error || "Training failed");

        showToast("Model trained successfully");
        setTimeout(() => {
            window.location.href = data.redirect;
        }, 700);
    } catch (err) {
        showToast(err.message, "error");
        hideLoading();
    }
}

async function analyzeBiasRedirect() {
    showLoading("Running bias analysis...");
    try {
        const response = await fetch("/api/analyze", { method: "POST" });
        const data = await response.json();

        if (!response.ok) throw new Error(data.error || "Bias analysis failed");

        showToast("Bias analysis completed");
        setTimeout(() => {
            window.location.href = data.redirect;
        }, 650);
    } catch (err) {
        showToast(err.message, "error");
        hideLoading();
    }
}

async function saveReport() {
    showLoading("Saving report...");
    try {
        const response = await fetch("/api/generate-report");
        const data = await response.json();

        if (!response.ok) throw new Error(data.error || "Save failed");

        latestGeneratedReport = data.report;
        showToast("Report saved successfully");
        setTimeout(() => {
            window.location.href = "/reports";
        }, 650);
    } catch (err) {
        showToast(err.message, "error");
    } finally {
        hideLoading();
    }
}

async function generateReportModal() {
    showLoading("Saving and previewing report...");
    try {
        const response = await fetch("/api/generate-report");
        const data = await response.json();

        if (!response.ok) throw new Error(data.error || "Report generation failed");

        latestGeneratedReport = data.report;
        document.getElementById("report-content").innerHTML = `<pre>${JSON.stringify(data.report, null, 2)}</pre>`;
        document.getElementById("report-modal").style.display = "grid";
        showToast("Report saved");
    } catch (err) {
        showToast(err.message, "error");
    } finally {
        hideLoading();
    }
}

function closeReportModal() {
    const modal = document.getElementById("report-modal");
    if (modal) modal.style.display = "none";
}

function downloadCurrentReportJson() {
    if (!latestGeneratedReport) {
        showToast("No report available", "error");
        return;
    }

    const blob = new Blob([JSON.stringify(latestGeneratedReport, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "bias_report.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
}

async function deleteReport(reportId) {
    const ok = confirm("Delete this report permanently?");
    if (!ok) return;

    showLoading("Deleting report...");
    try {
        const response = await fetch(`/api/reports/${reportId}`, {
            method: "DELETE"
        });

        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Delete failed");

        showToast("Report deleted successfully");
        setTimeout(() => {
            window.location.href = "/reports";
        }, 600);
    } catch (err) {
        showToast(err.message, "error");
    } finally {
        hideLoading();
    }
}

document.addEventListener("DOMContentLoaded", () => {
    setupSigninForm();
    setupSignupForm();
    setupUploadPage();
});