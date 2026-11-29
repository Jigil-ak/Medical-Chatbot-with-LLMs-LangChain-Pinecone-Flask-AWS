(() => {
    const chatbox = document.getElementById("chatbox");
    const chatForm = document.getElementById("chatForm");
    const userInput = document.getElementById("userInput");
    const sendBtn = document.getElementById("sendBtn");
    const clearBtn = document.getElementById("clearBtn");
    const welcomeTemplate = document.getElementById("welcomeState")?.cloneNode(true) || null;

    let isSending = false;

    function formatTime(date = new Date()) {
        return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    }

    function scrollToBottom() {
        chatbox.scrollTop = chatbox.scrollHeight;
    }

    function updateControls() {
        const hasText = userInput.value.trim().length > 0;
        sendBtn.disabled = isSending || !hasText;
        userInput.disabled = isSending;
    }

    function resizeInput() {
        userInput.style.height = "auto";
        userInput.style.height = `${Math.min(userInput.scrollHeight, 130)}px`;
    }

    function removeWelcomeState() {
        const currentWelcome = document.getElementById("welcomeState");
        if (currentWelcome) {
            currentWelcome.remove();
        }
    }

    function createBotAvatar() {
        const avatar = document.createElement("div");
        avatar.className = "avatar bot";
        avatar.setAttribute("aria-hidden", "true");
        avatar.innerHTML = `
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M12 6v12"/>
                <path d="M6 12h12"/>
            </svg>
        `;
        return avatar;
    }

    function appendInlineBold(parent, text) {
        const parts = text.split(/(\*\*[^*]+\*\*)/g);
        for (const part of parts) {
            if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
                const strong = document.createElement("strong");
                strong.textContent = part.slice(2, -2);
                parent.appendChild(strong);
            } else if (part) {
                parent.appendChild(document.createTextNode(part));
            }
        }
    }

    function renderBotText(container, text) {
        const lines = text.replace(/\r\n/g, "\n").split("\n");
        let listEl = null;

        for (const rawLine of lines) {
            const line = rawLine.trim();
            if (!line) {
                listEl = null;
                continue;
            }

            if (/^[-*•]\s+/.test(line)) {
                if (!listEl) {
                    listEl = document.createElement("ul");
                    container.appendChild(listEl);
                }
                const li = document.createElement("li");
                appendInlineBold(li, line.replace(/^[-*•]\s+/, ""));
                listEl.appendChild(li);
            } else {
                listEl = null;
                const p = document.createElement("p");
                appendInlineBold(p, line);
                container.appendChild(p);
            }
        }
    }

    function appendUserMessage(text) {
        removeWelcomeState();

        const row = document.createElement("div");
        row.className = "message-row user";

        const stack = document.createElement("div");
        stack.className = "message-stack";

        const bubble = document.createElement("div");
        bubble.className = "bubble";
        bubble.textContent = text;

        const meta = document.createElement("div");
        meta.className = "message-meta";
        meta.textContent = `You · ${formatTime()}`;

        stack.appendChild(bubble);
        stack.appendChild(meta);
        row.appendChild(stack);
        chatbox.appendChild(row);
        scrollToBottom();
    }

    function appendBotMessage(text, isError = false) {
        removeWelcomeState();

        const row = document.createElement("div");
        row.className = "message-row bot";

        const avatar = createBotAvatar();
        const stack = document.createElement("div");
        stack.className = "message-stack";

        const bubble = document.createElement("div");
        bubble.className = isError ? "bubble error" : "bubble bot-text";

        if (isError) {
            bubble.textContent = text;
        } else {
            renderBotText(bubble, text);
        }

        const meta = document.createElement("div");
        meta.className = "message-meta";

        const timeLabel = document.createElement("span");
        timeLabel.textContent = `Medical Chatbot · ${formatTime()}`;
        meta.appendChild(timeLabel);

        if (!isError && navigator.clipboard) {
            const copyBtn = document.createElement("button");
            copyBtn.type = "button";
            copyBtn.className = "copy-btn";
            copyBtn.textContent = "Copy";
            copyBtn.addEventListener("click", async () => {
                try {
                    await navigator.clipboard.writeText(text);
                    copyBtn.textContent = "Copied";
                    setTimeout(() => {
                        copyBtn.textContent = "Copy";
                    }, 1500);
                } catch {
                    copyBtn.textContent = "Copy failed";
                }
            });
            meta.appendChild(copyBtn);
        }

        stack.appendChild(bubble);
        stack.appendChild(meta);
        row.appendChild(avatar);
        row.appendChild(stack);
        chatbox.appendChild(row);
        scrollToBottom();
    }

    function showTypingIndicator() {
        const row = document.createElement("div");
        row.className = "message-row bot";
        row.id = "typingIndicator";

        const avatar = createBotAvatar();
        const stack = document.createElement("div");
        stack.className = "message-stack";

        const bubble = document.createElement("div");
        bubble.className = "bubble typing-bubble";
        bubble.innerHTML = `
            <span class="typing-dots" aria-hidden="true">
                <span></span><span></span><span></span>
            </span>
            <span class="typing-label">Searching medical context...</span>
        `;

        stack.appendChild(bubble);
        row.appendChild(avatar);
        row.appendChild(stack);
        chatbox.appendChild(row);
        scrollToBottom();
    }

    function hideTypingIndicator() {
        const indicator = document.getElementById("typingIndicator");
        if (indicator) {
            indicator.remove();
        }
    }

    async function sendMessage(overrideText = null) {
        const message = (overrideText ?? userInput.value).trim();
        if (!message || isSending) {
            return;
        }

        isSending = true;
        if (overrideText === null) {
            userInput.value = "";
            resizeInput();
        }
        updateControls();

        appendUserMessage(message);
        showTypingIndicator();

        try {
            const response = await fetch("/chat", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                },
                body: JSON.stringify({ message }),
            });

            let data = {};
            try {
                data = await response.json();
            } catch {
                data = {};
            }

            hideTypingIndicator();

            if (!response.ok) {
                const errMsg = data.error || "Something went wrong. Please try again.";
                appendBotMessage(errMsg, true);
                return;
            }

            appendBotMessage(data.response || "No response received.");
        } catch {
            hideTypingIndicator();
            appendBotMessage(
                "Unable to reach the server. Please check your connection and try again.",
                true
            );
        } finally {
            isSending = false;
            updateControls();
            userInput.focus();
        }
    }

    function bindSuggestionChips(root) {
        const chips = root.querySelectorAll(".suggestion-chip");
        for (const chip of chips) {
            chip.addEventListener("click", () => {
                const question = chip.getAttribute("data-question");
                if (question) {
                    sendMessage(question);
                }
            });
        }
    }

    function resetChat() {
        if (isSending) {
            return;
        }
        chatbox.replaceChildren();
        if (welcomeTemplate) {
            const freshWelcome = welcomeTemplate.cloneNode(true);
            bindSuggestionChips(freshWelcome);
            chatbox.appendChild(freshWelcome);
        }
        userInput.value = "";
        resizeInput();
        updateControls();
        userInput.focus();
    }

    chatForm.addEventListener("submit", (event) => {
        event.preventDefault();
        sendMessage();
    });

    userInput.addEventListener("input", () => {
        resizeInput();
        updateControls();
    });

    userInput.addEventListener("keydown", (event) => {
        if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            sendMessage();
        }
    });

    clearBtn.addEventListener("click", resetChat);
    bindSuggestionChips(chatbox);
    updateControls();
    userInput.focus();
})();
