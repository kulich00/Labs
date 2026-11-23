const form = document.querySelector('#quiz-form');
const card = document.querySelector('#question-card');
const nextButton = document.querySelector('#next-button');
const status = document.querySelector('#load-status');
const progress = document.querySelector('#progress');
const progressLabel = document.querySelector('#progress-label');
const result = document.querySelector('#quiz-result');
const resultTitle = document.querySelector('#result-title');
const scoreText = document.querySelector('#score');
const restartButton = document.querySelector('#restart-button');

let questions = [];
let currentIndex = 0;
let score = 0;

async function loadQuestions() {
    try {
        const response = await fetch('questions.json');
        if (!response.ok) {
            throw new Error('HTTP ' + response.status);
        }

        const data = await response.json();
        if (!Array.isArray(data) || data.length === 0 || !data.every(isValidQuestion)) {
            throw new Error('Неверный формат вопросов');
        }

        questions = data;
        status.hidden = true;
    } catch {
        status.textContent = 'Не удалось загрузить вопросы. Доступен пробный вопрос.';
        questions = [{
            question: 'Какой тег используется для ссылки?',
            options: ['<a>', '<img>', '<ul>'],
            correctIndex: 0,
        }];
    }

    startQuiz();
}

function isValidQuestion(item) {
    return item && typeof item.question === 'string'
        && Array.isArray(item.options) && item.options.length >= 2
        && item.options.every(option => typeof option === 'string')
        && Number.isInteger(item.correctIndex)
        && item.correctIndex >= 0 && item.correctIndex < item.options.length;
}

function updateProgress() {
    progress.max = questions.length;
    progress.value = currentIndex;
    progressLabel.textContent = `Отвечено: ${currentIndex} из ${questions.length}`;
}

function renderQuestion() {
    const current = questions[currentIndex];
    const fieldset = document.createElement('fieldset');
    const legend = document.createElement('legend');
    legend.tabIndex = -1;
    legend.textContent = `${currentIndex + 1}. ${current.question}`;
    fieldset.append(legend);

    for (const [index, text] of current.options.entries()) {
        const label = document.createElement('label');
        const radio = document.createElement('input');
        radio.type = 'radio';
        radio.name = 'answer';
        radio.value = index;
        radio.required = true;
        label.append(radio, document.createTextNode(text));
        fieldset.append(label);
    }

    card.replaceChildren(fieldset);
    const isLast = currentIndex === questions.length - 1;
    nextButton.textContent = isLast ? 'Показать результат' : 'Следующий вопрос';
    return legend;
}

function startQuiz() {
    currentIndex = 0;
    score = 0;
    result.hidden = true;
    form.hidden = false;
    updateProgress();
    return renderQuestion();
}

form.addEventListener('submit', event => {
    event.preventDefault();
    const selected = form.querySelector('input[name="answer"]:checked');
    if (!selected) return;

    if (Number(selected.value) === questions[currentIndex].correctIndex) {
        score += 1;
    }

    currentIndex += 1;
    updateProgress();

    if (currentIndex < questions.length) {
        renderQuestion().focus();
    } else {
        form.hidden = true;
        result.hidden = false;
        scoreText.textContent = `Правильных ответов: ${score} из ${questions.length}.`;
        resultTitle.focus();
    }
});

restartButton.addEventListener('click', () => startQuiz().focus());
loadQuestions();
