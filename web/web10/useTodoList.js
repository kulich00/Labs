import { ref, computed, watch } from 'vue';

const storageKey = 'web10-tasks';

export function useTodoList() {
    const text = ref('');
    const tasks = ref([]);
    const storageError = ref('');

    try {
        const saved = JSON.parse(localStorage.getItem(storageKey) ?? '[]');
        if (Array.isArray(saved)) {
            tasks.value = saved.filter(task =>
                typeof task?.id === 'string' && typeof task.text === 'string'
                && typeof task.done === 'boolean'
            );
        }
    } catch {
        storageError.value = 'Не удалось прочитать сохранённые задачи.';
    }

    const remaining = computed(() => tasks.value.filter(task => !task.done).length);

    // deep отслеживает и изменения полей внутри каждой задачи.
    watch(tasks, updated => {
        try {
            localStorage.setItem(storageKey, JSON.stringify(updated));
            storageError.value = '';
        } catch {
            storageError.value = 'Не удалось сохранить изменения в браузере.';
        }
    }, { deep: true });

    function addTask() {
        const title = text.value.trim();
        if (!title) return;

        tasks.value.push({ id: crypto.randomUUID(), text: title, done: false });
        text.value = '';
    }

    function toggleTask(id) {
        const task = tasks.value.find(task => task.id === id);
        task.done = !task.done;
    }

    function editTask(id, title) {
        const task = tasks.value.find(task => task.id === id);
        task.text = title.trim();
    }

    function removeTask(id) {
        tasks.value = tasks.value.filter(task => task.id !== id);
    }

    return { text, tasks, remaining, storageError, addTask, toggleTask, editTask, removeTask };
}
