<script setup>
import { ref, reactive } from 'vue';
import checkedIcon from './checked.svg';
import emptyIcon from './empty.svg';

const count = ref(0);
const text = ref('');
const tasks = reactive([]);
let nextId = 1;

function addTask() {
    const title = text.value.trim();
    if (!title) return;

    tasks.push({ id: nextId++, text: title, done: false });
    text.value = '';
}
</script>

<template>
    <main>
        <h1>Счётчик и список дел</h1>
        <div class="counter">
            <button @click="count--" aria-label="Уменьшить">−</button>
            <output>{{ count }}</output>
            <button @click="count++" aria-label="Увеличить">+</button>
            <button @click="count = 0">Сбросить</button>
        </div>

        <h2>Список дел</h2>
        <form @submit.prevent="addTask">
            <input type="text" v-model="text" aria-label="Новая задача" placeholder="Новая задача" required>
            <button type="submit" :disabled="!text.trim()">Добавить</button>
        </form>
        <p v-if="tasks.length === 0">Список пуст.</p>
        <ul v-else>
            <li v-for="(task, index) in tasks" :key="task.id" @click="task.done = !task.done">
                <button :aria-pressed="task.done" class="task">
                    <img :src="task.done ? checkedIcon : emptyIcon" alt="" width="20" height="20">
                    <span :class="{ done: task.done }">{{ task.text }}</span>
                </button>
                <button @click.stop="tasks.splice(index, 1)">Удалить</button>
            </li>
        </ul>
    </main>
</template>
