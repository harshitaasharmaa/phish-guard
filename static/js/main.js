document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("urlForm");
    const input = document.getElementById("urlInput");
    const button = document.getElementById("checkBtn");
    const loading = document.getElementById("loadingIndicator");
    const errorBox = document.getElementById("errorBox");
    const errorTitle = document.getElementById("errorTitle");
    const errorMessage = document.getElementById("errorMessage");
    const resultBox = document.getElementById("resultBox");
    const systemStatus = document.getElementById("systemStatus");
    const statusText = document.getElementById("statusText");

    checkHealth();

    // QR Code Analyzer
    const qrForm = document.getElementById("qrForm");
    const qrImage = document.getElementById("qrImage");
    const qrButton = document.getElementById("qrButton");
    const additionalResult = document.getElementById("additionalResult");

    qrForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        additionalResult.classList.add("hidden");

        const file = qrImage.files[0];

        if (!file) {
            renderAdditionalMessage("QR Code Analysis", "Please select an image.");
            return;
        }

        if (file.size > 5 * 1024 * 1024) {
            renderAdditionalMessage("QR Code Analysis", "Image must be 5 MB or smaller.");
            return;
        }

        const formData = new FormData();
        formData.append("image", file);

        qrButton.disabled = true;
        qrButton.textContent = "Analyzing...";

        try {
            const response = await fetch("/analyze-qr", {
                method: "POST",
                body: formData
            });

            const data = await response.json();

            if (data.decoded_url) {
                renderAdditionalResult(
                    "QR Code Analysis",
                    data.message,
                    data.decoded_url,
                    data.url_scan_result
                );
            } else {
                renderAdditionalMessage(
                    "QR Code Analysis",
                    data.message || "Could not read this QR code."
                );
            }
        } catch (_error) {
            renderAdditionalMessage("QR Code Analysis", "Backend connection failed.");
        } finally {
            qrButton.disabled = false;
            qrButton.textContent = "Analyze QR Code";
        }
    });

    // Message Analyzer
    const messageForm = document.getElementById("messageForm");
    const messageInput = document.getElementById("messageInput");
    const messageButton = document.getElementById("messageButton");

    messageForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        additionalResult.classList.add("hidden");

        const message = messageInput.value.trim();

        if (!message) {
            renderAdditionalMessage("Message Analysis", "Please enter a message.");
            return;
        }

        messageButton.disabled = true;
        messageButton.textContent = "Analyzing...";

        try {
            const response = await fetch("/analyze-message", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({message})
            });

            const data = await response.json();

            if (!response.ok || data.status !== "success") {
                renderAdditionalMessage(
                    "Message Analysis",
                    data.message || "Analysis failed."
                );
                return;
            }

            const analysis = data.message_analysis;
            const warnings = analysis.warnings || [];
            const urlResults = data.url_scan_results || [];

            let details = `
                <p><strong>Result:</strong> ${escapeHtml(analysis.result)}</p>
                <p><strong>Risk:</strong> ${escapeHtml(analysis.risk)}</p>
                <h4>Why this result?</h4>
                ${warnings.length
                    ? `<ul>${warnings.map(w => `<li>${escapeHtml(w)}</li>`).join("")}</ul>`
                    : "<p>No obvious suspicious wording detected.</p>"}
            `;

            if (urlResults.length) {
                details += "<h4>Website link checks</h4>";

                urlResults.forEach(item => {
                    const scan = item.scan_result || {};

                    details += `
                        <p><strong>${escapeHtml(item.url)}</strong></p>
                        <p>${escapeHtml(scan.result || scan.message || "Scan completed")}</p>
                        <p>Risk: ${escapeHtml(scan.risk_level || "Not determined")}</p>
                    `;
                });
            }

            details += `<p class="result-disclaimer">${escapeHtml(analysis.message)}</p>`;

            renderAdditionalHtml("Message Analysis", details);

        } catch (_error) {
            renderAdditionalMessage("Message Analysis", "Backend connection failed.");
        } finally {
            messageButton.disabled = false;
            messageButton.textContent = "Analyze Message";
        }
    });

    // Display analysis results
    function renderAdditionalResult(title, message, url, scan) {
        let details = `
            <p>${escapeHtml(message)}</p>
            <p><strong>Decoded link:</strong> ${escapeHtml(url)}</p>
        `;

        if (scan) {
            details += `
                <p><strong>Website result:</strong>
                ${escapeHtml(scan.result || scan.message || "Not available")}</p>
                <p><strong>Risk:</strong>
                ${escapeHtml(scan.risk_level || "Not determined")}</p>
                <p>${escapeHtml(scan.summary || "")}</p>
            `;

            if (scan.suspicious_indicators && scan.suspicious_indicators.length) {
                details += `<h4>Why this result?</h4><ul>${
                    scan.suspicious_indicators.map(item =>
                        `<li>${escapeHtml(item)}</li>`
                    ).join("")
                }</ul>`;
            }
        }

        details += `<p class="result-disclaimer">
            A low-risk result does not guarantee website safety.
            Never open an unfamiliar QR link automatically.
        </p>`;

        renderAdditionalHtml(title, details);
    }

    function renderAdditionalMessage(title, message) {
        renderAdditionalHtml(title, `<p>${escapeHtml(message)}</p>`);
    }

    function renderAdditionalHtml(title, details) {
        additionalResult.innerHTML = `
            <section class="result-card medium">
                <div class="result-main">
                    <span class="result-kicker">PhishGuard security analysis</span>
                    <h3>${escapeHtml(title)}</h3>
                    ${details}
                </div>
            </section>
        `;

        additionalResult.classList.remove("hidden");
        additionalResult.scrollIntoView({
            behavior: "smooth",
            block: "nearest"
        });
    }


    form.addEventListener("submit", (event) => {
        event.preventDefault();
        analyze(input.value.trim());
    });

    document.querySelectorAll(".pill-btn").forEach((pill) => {
        pill.addEventListener("click", () => {
            input.value = pill.dataset.url || "";
            analyze(input.value.trim());
        });
    });

    async function checkHealth() {
        try {
            const response = await fetch("/health");
            const data = await response.json();
            if (response.ok && data.status === "healthy") {
                systemStatus.className = "status-indicator online";
                statusText.textContent = "Scanner ready";
            } else {
                systemStatus.className = "status-indicator degraded";
                statusText.textContent = "Model unavailable";
            }
        } catch (_error) {
            systemStatus.className = "status-indicator degraded";
            statusText.textContent = "Backend offline";
        }
    }

    async function analyze(url) {
        hideError();
        resultBox.classList.add("hidden");
        resultBox.innerHTML = "";

        if (!url) {
            showError("Enter a website address", "Please enter a URL before starting the scan.");
            return;
        }

        setLoading(true);
        try {
            const response = await fetch("/predict", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({url})
            });
            const data = await response.json();

            if (response.ok && data.status === "success") {
                renderResult(data, url);
            } else if (data.status === "domain_unresolved") {
                renderVerificationFailure(
                    "Website domain not found",
                    data.message || "No DNS address record was found for this hostname."
                );
            } else if (data.status === "dns_unavailable") {
    renderVerificationFailure(
        "Could not verify the domain",
        data.message || "DNS verification is temporarily unavailable. Please try again."
    );
} else if (data.status === "website_unavailable") {
    renderVerificationFailure(
        "Website Not Available",
        data.availability_check?.message || data.summary || "No active website could be verified."
    );
} else {
    showError(data.error || "Scan could not be completed", data.message || "Please check the URL and try again.");
}
        } catch (_error) {
            showError("Connection error", "PhishGuard could not communicate with the backend. Make sure the Flask server is running.");
        } finally {
            setLoading(false);
        }
    }

    function renderResult(data, url) {
        const risk = String(data.risk_level || "Medium").toLowerCase();
        const dns = data.dns_check || {};
        const website = data.availability_check || {};
        const indicators = Array.isArray(data.suspicious_indicators) ? data.suspicious_indicators : [];

        const dnsText = dns.exists === true
            ? "Domain found"
            : dns.exists === false
                ? "Domain not found"
                : "Could not verify";

        const websiteText = website.exists === true
            ? "Web server responded"
            : "Could not confirm response";

        const indicatorList = indicators.length
            ? `<ul class="result-indicators">${indicators.map(item => `<li>${escapeHtml(item)}</li>`).join("")}</ul>`
            : `<p class="result-muted">No obvious URL warning signs were detected.</p>`;

        resultBox.innerHTML = `
            <section class="result-card ${risk}">
                <div class="result-main">
                    <span class="result-kicker">PhishGuard scan result</span>
                    <h3>${escapeHtml(data.result || "Scan complete")}</h3>
                    <span class="risk-pill ${risk}">${escapeHtml(data.risk_level || "Unknown")} risk</span>
                    <p>${escapeHtml(data.summary || "")}</p>
                    <div class="scanned-url">${escapeHtml(url)}</div>
                </div>
                <div class="result-checks">
                    <div><span>Domain check</span><strong>${escapeHtml(dnsText)}</strong></div>
                    <div><span>Website check</span><strong>${escapeHtml(websiteText)}</strong></div>
                </div>
                <div class="result-warning">
                    <h4>Why this result?</h4>
                    ${indicatorList}
                </div>
                <p class="result-disclaimer">${escapeHtml(data.notice || "A low-risk result does not guarantee that a website is safe.")}</p>
            </section>
        `;
        resultBox.classList.remove("hidden");
    }

    function renderVerificationFailure(title, message) {
        resultBox.innerHTML = `
            <section class="result-card medium">
                <div class="result-main">
                    <span class="result-kicker">Website verification</span>
                    <h3>${escapeHtml(title)}</h3>
                    <p>${escapeHtml(message)}</p>
                </div>
                <p class="result-disclaimer">PhishGuard did not make a phishing or legitimate prediction because the domain could not be verified.</p>
            </section>
        `;
        resultBox.classList.remove("hidden");
    }

    function showError(title, message) {
        errorTitle.textContent = title;
        errorMessage.textContent = message;
        errorBox.classList.remove("hidden");
    }

    function hideError() {
        errorBox.classList.add("hidden");
    }

    function setLoading(active) {
        loading.classList.toggle("hidden", !active);
        button.disabled = active;
        button.querySelector(".btn-text").textContent = active ? "Checking..." : "Check URL";
    }

    function escapeHtml(value) {
        return String(value ?? "").replace(/[&<>"']/g, (character) => ({
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#039;"
        })[character]);
    }
});
