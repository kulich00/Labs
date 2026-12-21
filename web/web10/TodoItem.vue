<script setup>
import { ref } from 'vue';

const props = defineProps({ task: { type: Object, required: true } });
const emit = defineEmits(['toggle', 'edit', 'remove']);

const editing = ref(false);
const draft = ref('');

function startEdit() {
    draft.value = props.task.text;
    editing.value = true;
}

function saveEdit() {
    if (!draft.value.trim()) return;
    emit('edit', draft.value);
    editing.value = false;
}
</script>

<template>
    <li>
        <form v-if="editing" @submit.prevent="saveEdit" @keydown.esc="editing = false">
            <input type="text" v-model="draft" aria-label="Текст задачи" required>
            <button type="submit" :disabled="!draft.trim()">Сохранить</button>
            <button type="button" @click="editing = false">Отмена</button>
        </form>
        <template v-else>
            <label>
                <input type="checkbox" :checked="task.done" @change="emit('toggle')">
                <span :class="{ done: task.done }">{{ task.text }}</span>
            </label>
            <button @click="startEdit">Изменить</button>
            <button @click="emit('remove')">Удалить</button>
        </template>
    </li>
</template>
