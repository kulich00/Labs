<script setup>
import { useTodoList } from './useTodoList.js';
import TodoItem from './TodoItem.vue';

const { text, tasks, remaining, storageError, addTask, toggleTask, editTask, removeTask } = useTodoList();
</script>

<template>
    <main>
        <h1>Список дел</h1>
        <form @submit.prevent="addTask">
            <input type="text" v-model="text" aria-label="Новая задача" placeholder="Новая задача" required>
            <button type="submit" :disabled="!text.trim()">Добавить</button>
        </form>
        <p role="status">Осталось задач: {{ remaining }}</p>
        <p v-if="storageError" role="alert">{{ storageError }}</p>
        <ul v-if="tasks.length">
            <todo-item v-for="task in tasks" :key="task.id" :task="task"
                @toggle="toggleTask(task.id)"
                @edit="editTask(task.id, $event)"
                @remove="removeTask(task.id)">
            </todo-item>
        </ul>
    </main>
</template>
