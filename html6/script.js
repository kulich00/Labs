const form = document.querySelector('#quiz-form');
const card = document.querySelector('#question-card');
const nextButton = document.querySelector('#next-button');
const submitError = document.querySelector('#submit-error');
const status = document.querySelector('#load-status');
const progress = document.querySelector('#progress');
const progressLabel = document.querySelector('#progress-label');
const result = document.querySelector('#quiz-result');
const resultTitle = document.querySelector('#result-title');
const scoreText = document.querySelector('#score');
const restartButton = document.querySelector('#restart-button');

let questions = [];
let answers = [];
let practiceMode = false;

async function loadQuestions() {
    try {
        const response = await fetch('/api/questions');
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
        practiceMode = true;
        status.textContent = 'Не удалось загрузить вопросы. Доступен пробный вопрос.';
        questions = [{
            question: 'Какой тег используется для ссылки?',
            options: ['<a>', '<img>', '<ul>'],
        }];
    }

    startQuiz();
}

function isValidQuestion(item) {
    return item && typeof item.question === 'string'
        && Array.isArray(item.options) && item.options.length >= 2
        && item.options.every(option => typeof option === 'string');
}

function updateProgress() {
    progress.max = questions.length;
    progress.value = answers.length;
    progressLabel.textContent = `Отвечено: ${answers.length} из ${questions.length}`;
}

function renderQuestion() {
    const currentIndex = answers.length;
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
    answers = [];
    submitError.hidden = true;
    result.hidden = true;
    form.hidden = false;
    updateProgress();
    return renderQuestion();
}

async function checkAnswers(choices) {
    if (practiceMode) {
        return { score: choices[0] === 0 ? 1 : 0, total: 1 };
    }

    const response = await fetch('/api/result', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ answers: choices }),
    });
    if (!response.ok) {
        throw new Error('HTTP ' + response.status);
    }
    return response.json();
}

form.addEventListener('submit', async event => {
    event.preventDefault();
    const selected = form.querySelector('input[name="answer"]:checked');
    if (!selected || nextButton.disabled || form.hidden) return;

    const choices = [...answers, Number(selected.value)];
    if (choices.length < questions.length) {
        answers = choices;
        updateProgress();
        renderQuestion().focus();
        return;
    }

    const fieldset = card.querySelector('fieldset');
    nextButton.disabled = true;
    fieldset.disabled = true;
    submitError.hidden = true;

    try {
        const { score, total } = await checkAnswers(choices);
        answers = choices;
        updateProgress();
        form.hidden = true;
        result.hidden = false;
        scoreText.textContent = `Правильных ответов: ${score} из ${total}.`;
        resultTitle.focus();
    } catch {
        submitError.textContent = 'Не удалось получить результат. Повторите попытку.';
        submitError.hidden = false;
    } finally {
        nextButton.disabled = false;
        fieldset.disabled = false;
        if (!form.hidden) nextButton.focus();
    }
});

restartButton.addEventListener('click', () => startQuiz().focus());
loadQuestions();
