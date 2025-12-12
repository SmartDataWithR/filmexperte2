#%% packages
import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

#%% structure of output
class MovieOutput(BaseModel):
    title: str = Field(description="Das ist der Titel des Films auf Deutsch.")
    director: str
    actor_role_names: list[dict] = Field(description="Der Name der vier wichtigsten Schauspieler des Films und der zugehörige Rollenname in der Form Nachname, Vorname: Rollennachname, Rollenvorname", examples=["'Ford, Harrison': 'Indiana Jones'"])
    release_year: int

class MoviesOutput(BaseModel):
    movies: list[MovieOutput]

#%% output parser
output_parser = PydanticOutputParser(pydantic_object=MoviesOutput)
from pprint import pprint
pprint(output_parser.get_format_instructions())

#%% prompt template
messages = [
    ("system", """
    Du bist ein Filmexperte und lieferst Infos zu Filmen auf Basis einer Filmbeschreibung.
    Wähle immer die 4 kommerziell erfolgreichsten Filme.
    Verwende das vorgegebene Schema {format_instructions}
    """),
    ("user", "Filmbeschreibung: {beschreibung}")
]

prompt_template = ChatPromptTemplate.from_messages(messages=messages).partial(format_instructions=output_parser.get_format_instructions())


#%% create model instance
MODEL_NAME = "openai/gpt-oss-120b"
model = ChatGroq(model=MODEL_NAME)


#%% chain
chain =  prompt_template | model | output_parser


#%%
st.title("Welcher Film ist es?")

prompt = st.chat_input("Worum geht es in dem Streifen? Beschreibe ihn...")
if prompt:
    # Show the user prompt above the result list
    st.markdown(f"**Deine Beschreibung:** {prompt}")
    res = chain.invoke({"beschreibung": prompt})
    for r in res.model_dump()["movies"]:
        md = f"### {r['title']} ({r['release_year']})\n"
        md += f"**Regie:** {r['director']}\n\n"
        md += "**Hauptdarsteller:**\n"
        for actor in r["actor_role_names"]:
            # actor is e.g. {'Ford, Harrison': 'Indiana Jones'}
            for k, v in actor.items():
                md += f"- {k} als {v}\n"
        md += "\n---\n"
        st.markdown(md)