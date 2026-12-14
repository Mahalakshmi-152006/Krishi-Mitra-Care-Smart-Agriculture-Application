const chatForm = document.getElementById("chat-form");
const questionInput = document.getElementById("question");
const chatMessages = document.getElementById("chat-messages");
const languageSelect = document.getElementById("language");
const voiceBtn = document.getElementById("voice-btn");
const voiceStatus = document.getElementById("voice-status");

let lastAnswer = "";

const languageCodes = {
    en: "en-IN",
    kn: "kn-IN",
    hi: "hi-IN"
};

// Voice input
const SpeechRecognition =
    window.SpeechRecognition || window.webkitSpeechRecognition;

if (SpeechRecognition) {
    const recognition = new SpeechRecognition();

    recognition.continuous = false;
    recognition.interimResults = false;

    voiceBtn.addEventListener("click", () => {
        recognition.lang =
            languageCodes[languageSelect.value] || "en-IN";

        voiceStatus.textContent = "Listening... Speak now.";

        recognition.start();
    });

    recognition.onresult = (event) => {
        const spokenText =
            event.results[0][0].transcript;

        questionInput.value = spokenText;
        voiceStatus.textContent = "Voice captured successfully.";

        chatForm.requestSubmit();
    };

    recognition.onerror = () => {
        voiceStatus.textContent =
            "Voice recognition failed. Please try again.";
    };

    recognition.onend = () => {
        if (voiceStatus.textContent === "Listening... Speak now.") {
            voiceStatus.textContent = "Listening stopped.";
        }
    };

} else {
    voiceBtn.disabled = true;
    voiceStatus.textContent =
        "Voice recognition is not supported in this browser.";
}

// Send chat question
chatForm.addEventListener("submit", async (event) => {
    event.preventDefault();

    const question = questionInput.value.trim();

    if (!question) return;

    const userMessage = document.createElement("p");
    userMessage.textContent = "You: " + question;
    chatMessages.appendChild(userMessage);

    questionInput.value = "";

    const loading = document.createElement("p");
    loading.textContent = "Krishi Mitra AI is thinking...";
    chatMessages.appendChild(loading);

    try {
        const response = await fetch("/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                question: question,
                language: languageSelect.value
            })
        });

        const data = await response.json();

        loading.remove();

        if (!response.ok) {
            throw new Error(data.error || "Chat request failed");
        }

        lastAnswer = data.answer;

        const botMessage = document.createElement("p");
        botMessage.className = "bot-message";
        botMessage.textContent = "Krishi Mitra AI: " + data.answer;

        chatMessages.appendChild(botMessage);

        chatMessages.scrollTop = chatMessages.scrollHeight;

    } catch (error) {
        loading.textContent =
            "Unable to connect to the chatbot. Please try again.";
    }
});

// Speak chatbot answer
document.getElementById("speak-btn").addEventListener("click", () => {
    if (!lastAnswer) {
        voiceStatus.textContent = "Ask a question first.";
        return;
    }

    const speech = new SpeechSynthesisUtterance(lastAnswer);

    speech.lang =
        languageCodes[languageSelect.value] || "en-IN";

    speech.rate = 0.9;

    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(speech);
});