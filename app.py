import streamlit as st
import tensorflow as tf
import numpy as np
import json


st.set_page_config(page_title="HelpDesk AI", page_icon="🎫")


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model('modelo_tickets.keras')
    return model

@st.cache_data
def load_classes():
    with open('classes.json', 'r') as f:
        return json.load(f)

model = load_model()
class_names = load_classes()


def get_priority(text):
    text_lower = text.lower()
    urgent_keywords = ['urgent', 'outage', 'error', 'locked', 'critical', 'down', 'immediately']
    high_keywords = ['failed', 'issue', 'problem', 'charged', 'help']
    
    if any(word in text_lower for word in urgent_keywords):
        return "🔴 Alta"
    elif any(word in text_lower for word in high_keywords):
        return "🟡 Media"
    else:
        return "🟢 Baja"


st.title(" HelpDesk AI - Enrutador Inteligente")
st.markdown("Ingresa un ticket de soporte y la IA te dirá a qué departamento debe ir y su prioridad.")


ticket_input = st.text_area("Escribe el ticket aquí:", height=150, placeholder="Ej: Mi cuenta está bloqueada y no puedo acceder...")

if st.button("Clasificar Ticket"):
    if ticket_input:
       
        prediction = model.predict([ticket_input])
        predicted_class_index = np.argmax(prediction)
        predicted_department = class_names[predicted_class_index]
        confidence = np.max(prediction) * 100

    
        priority = get_priority(ticket_input)

       
        st.subheader("Resultado del Análisis")
        col1, col2 = st.columns(2)
        with col1:
            st.success(f"**Departamento:** {predicted_department}")
        with col2:
            st.warning(f"**Prioridad Sugerida:** {priority}")
        
        st.info(f"**Confianza del modelo:** {confidence:.2f}%")
        
       
        st.progress(int(confidence))
        
       
        st.subheader("Respuesta Sugerida")
        respuesta = f"Hemos recibido tu ticket. Ha sido enrutado al departamento de **{predicted_department}** con prioridad **{priority}**. Un agente te contactará pronto."
        st.text_area("Copia y pega esta respuesta:", respuesta, height=100)
    else:
        st.warning("Por favor, ingresa un ticket antes de clasificar.")