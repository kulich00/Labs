const form = document.querySelector('#task-form');
const input = document.querySelector('#task-input');
const list = document.querySelector('#task-list');
const storageKey = 'html5-tasks';

function saveTasks() {
    const tasks = Array.from(list.children, item => ({
        text: item.querySelector('.task-text').textContent,
        completed: item.querySelector('input').checked,
    }));

    try {
        sessionStorage.setItem(storageKey, JSON.stringify(tasks));
    } 
    catch {}
}

function addTask(text, completed = false) {
    const item = document.createElement('li');
    item.classList.add('task');
    item.classList.toggle('completed', completed);

    const label = document.createElement('label');
    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.checked = completed;

    const title = document.createElement('span');
    title.classList.add('task-text');
    title.textContent = text;
    label.append(checkbox, title);

    checkbox.addEventListener('change', () => {
        item.classList.toggle('completed', checkbox.checked);
        saveTasks();
    });

    const removeButton = document.createElement('button');
    removeButton.type = 'button';
    removeButton.textContent = 'Удалить';
    removeButton.setAttribute('aria-label', 'Удалить задачу: ' + text);
    removeButton.addEventListener('click', () => {
        item.remove();
        saveTasks();
        input.focus();
    });

    item.append(label, removeButton);
    list.append(item);
}

function loadTasks() {
    try {
        const tasks = JSON.parse(sessionStorage.getItem(storageKey));
        if (!Array.isArray(tasks)) return;

        for (const task of tasks) {
            if (typeof task?.text === 'string') {
                addTask(task.text, task.completed === true);
            }
        }
    } 
    catch {}
}

form.addEventListener('submit', event => {
    event.preventDefault();
    const text = input.value.trim();

    if (!text) {
        input.value = '';
        input.reportValidity(); 
        return;
    }

    addTask(text);
    saveTasks();
    form.reset();
    input.focus();
});

loadTasks();
