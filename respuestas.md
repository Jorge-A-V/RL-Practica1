# 1A Número Celdas Acciones y Estrategia

El entorno es un GRID de 6x6. Tenemos entonces 36 celdas dentro de dicho entorno. Tenemos también 2 celdas terminales (la gema recompensa en [1,4] y la celda penalización en [0,2]). Son entonces 34 celdas no terminales en las que el agente puede actuar.

El agente tiene dispoinbles cuatro movimientos, abajo, arriba, derecha e izquierda. Si tenemos en cuenta que las acciones de salida del tablero hacen que el agenete se quede en el sitio tenemos entonces 34 x 4 = 136 entradas en la Q-table.

Dado que la casilla penalización está directamente debajo en el grid (empezamos en [0,0] y la penalización está en [0,2]) la estrategia más obvia es que el agente se desplaze a la columna 1 y vaya directo a [1,4] realizando así 4 movimientos. También se podría bajar 1, desplazarse al 1, y de ahí bajar hasta el [1,4] (análogas en 5 movimientos).

# 1B Describir métodos __init__ get_action y learn

__init__: Init es lo que se usa en python como constructor, es la función que inicial el objeto al invocarlo. En este caso la funnción init tiene una sola propiedad que son las acciones que se permiten al agente [0,1,2,3] que indica los movimientos que puede hacer en el tablero que se explicaron en 1A.

Internamente tiene hardcodeado varios parámetros para el agente:
- El ya mencionado actions (array de movimientos)
- Learning rate que es el factor de aprendizaje y que es un float (0.25) que indica cuando pesa la experiencia frente a la estimación acutal al actualizar Q.
- Discount factor que es el factor de descuento que valora la recompensa futura frente a la inmediata (0.9)
- Epsilon, que denota la posibilidad de explorar (acción aleatoria) frente a explotar (mejor movimiento de la Q-table) que vale 0.15
- q_table define un diccionario donde se pone la posición actual [x,y] y devuelve un array con los valroes por acción para los movimientos

```py
    def __init__(self, actions=[0,1,2,3]):
        self.actions = actions
        self.learning_rate = 0.25
        self.discount_factor = 0.9
        self.epsilon = 0.15        	# TODO --> SE MODIFICA PARA LA PREGUNTA 1E y 2B
        self.q_table = defaultdict(lambda: [DEF_Q_V, DEF_Q_V, DEF_Q_V, DEF_Q_V])

        # La variable q_table es una estructura de tipo diccionario, donde la clave es una entrada del tipo [x, y]
        # y cada valor es un array con cuatro valores, una por acción (up,down,left,right). El valor por defecto
        # de estas entradas es DEF_Q_V (inicialmente a 0)
```

get_action: es la función que se usa para elegir la siguiente acción. Lo que se hace es tirar una moneda con el random, teniendo un 15% de probabilidades de que salga explorar (que devuelve una acción aleatoria de las dispomibles) y explotar (donde se escoge la acción con mejor puntuación de la q value (argmax)). Recibe como argumento el estado actual.

```py
    # get action for the state according to the q function table
    # agent pick action of epsilon-greedy policy
    def get_action(self, state):
        if np.random.rand() < self.epsilon:
            # take random action
            action = np.random.choice(self.actions)
        else:
            # take action according to the q function table
            state_action = self.q_table[state]
            action, _ = self.arg_max(state_action)
        return action
```

learn: recibe como parametros el estado actual, la acción, el reward y el siguiente estado. Tal y como indica el comentario se ejecuta la ecuación de Bellman tal que:

Q(s,a) <- Q(s,a) + learning rate * [reward + discount * max_a' (Q(s',a')) - Q(s,a)]

Dentro del main lo que se hace es un bucle de aprendizaje.
1) Se empieza con el entorno reseteado (estado inicial)
2) Mientras no termine el episodio, se escoge una accion con el get_action, se ejecuta con el env.step en el entorno, se obtiene el reward y el nuevo estado y se actaliza la Q-table con el learn
3) Se termina el episodio pintando la política y se pasa al siguiente

En algún momento se espera que se converga de manera que haya una política óptima en la Q-table que evite las X y alcance la gema

```py
    # update q function with sample <s, a, r, s'>
    def learn(self, state, action, reward, next_state):
        current_q = self.q_table[state][action]
        # using Bellman Optimality Equation to update q function
        new_q = reward + self.discount_factor * max(self.q_table[next_state])
        self.q_table[state][action] += self.learning_rate * (new_q - current_q)
```

# 1C Estrategia aprendida tras 50 y 500 episodios

Al realizar 50 episodios con la probabilidad de exploración al 15% podemos observar una tendencia clara en la que el agente acaba escogiendo uno de los dos caminos que se mencionaban en el apartado 1A. Sin embargo no necesariamente siempre acaba siguiendo uno de esos caminos (por la exploracion) y podemos ver como realmente es unicamente en esas columnas visitada habitualmente (0, 1) en la que se establece una direccionalidad correcta. En una gran cantidad de celdas del grid sigue habiendo un empate de flechas (al no haberse visitado) por lo que un mal camino exploratorio causa una ejecución notablemente peor.

Al realizar las 500 podemos ver como la políica queda actualizada perfectamente. En el caso de mi ejecución el robot prefiere el segundo camino propuesto (bajar 1, 1 derecha, bajar el resto) pero podemos ver de manera clara indicado por las flechas que la política esta actualizada perfectamente para que el agente llegue siempre a la gema y además por el camino más rápido.

# Modificacion 1A

Mecanismo detección convergencia algoritmo ->

# Pregunta 1D Describe los criterios por los que se selecciona dicha conversion

En este caso, lo que normalmente sería la opción más clara que es ver que la variación de los Q-Valores no cambia durante un tiempo no es una opción especialmebte viable, puesto que una tasa de exploración del 15% indica una cantidad no despreciable de acciones aleatorias en las ejecuciones, y que por ende van a dar una señal de variación de estos Q-Valores aunque no sea significactiva.

Por ende, a parte de esta solución, tiene sentido observar la convergencia de la política en sí durante N episodios consecutivos. Para esto nos fijamos en lo que sería la politica "greedy" que tomaríamos en el caso de que no hubiera un ratio de exploración y solamente tomasemos el argmax en todas las decisiones.

Para ello se ha relizado la siguiente transformación del código para que funcionase y que convergiese.

Por un lado se ha cambiado el prev_q_agent.q_table.copy() por un copy.deepcopy(prev_q_agent.q_table) puesto que sino los arrays de codigo que se tienen dentro de la tabla seguirían siendo mutables y por ende iguales tanto para el agente actual como el previo.

Luego dentro del apartado modificable se ha introducido el siguiente snippet de código:

```py
        if not converged:
        
             ### AQUÍ SE DEBE INTEGRAR LA LÓGICA QUE COMPRUEBE QUE SE HAN CONVERGIDO ##

            def _greedy_policy(q_table):
                politica = {}
                for estado, valores in q_table.items():
                    politica[estado] = max(range(len(valores)), key=lambda i: valores[i])
                return politica

            if episode == 0:
                politicas_iguales = 0
                variacion_q_cero = 0
            
            politica_previa = _greedy_policy(prev_q_table)
            politica_nueva = _greedy_policy(agent.q_table)

            if politica_previa == politica_nueva:
                politicas_iguales +=1
            else:
                politicas_iguales = 0

            variacion_q = 0.0

            for estado, valores in agent.q_table.items():
                if estado in prev_q_table:
                    for i in range(len(valores)):
                        diferencia = abs(valores[i] - prev_q_table[estado][i])
                        if diferencia > variacion_q:
                            variacion_q = diferencia

            # Pq python a veces pone numeros aleatorios al final de los 0 flotantes 0.0...1
            if variacion_q < 10e-4 and len(agent.q_table) > 0:
                variacion_q_cero += 1
            else:
                variacion_q_cero = 0

            if variacion_q_cero >= 10 or politicas_iguales >= 10 :
                print(f"El algoritmo ha convergido tras {episode} episodios")
                converged = True
```

El funcionamiento de este código es muy sencillo. Por un lado definimos una funcion temporal que sirve para extraer el camino greedy que escoge el agente en esa q_table si solo se sigue el máximo (como la parte de explotar del get_action).

En el primer episodio definimos unos contadores, politicas_iguales y variacion_q_cero que iran almacenando (respectivamente) iteraciones seguidas en las que la política greedy del agente es igual a la del anterior y en las que la variación de los q_tables es cercana a cero.

Para el primer caso simplemente usamos la función definida al prinncipio para extraer ambos caminos y los comparamos, sumando 1 si son iguales o reiniciando a cero si non.

En el caso de la variación de los q valores simplemente exploramos ambas tablas de q_valores y guardamos el cambio más grande, si ese cambio es mayor que 0, se reinicia el contador si no se suma 1. Como preveíamos anteriormente, dado al factor de exploración del 15% esta diferencia es bastante volatil.

Por último, escogemos el numero de iteraciones donde se tiene que mantener ambas tendencias a 50 y de esta manera si despues de 50 iteraciones en uno de ambos casos no hay cambios entonces paramos el algoritmo y lo damos por convergido. El 50 es un parámetro un poco arbitrario, 1 iteración son muy pocas pero perfectamente podrían ser 100.

Como nota, el parametro converged = False estaba dentro del bucle de episodios, se tuvo que mover afuera.

111 episodios.

# 1E convergencia del algoritmo con exploracion = 50%

257 episodios.

Con epilon al 50% convertimos la función de get_action a 50% exploración 50% explotación. Tiene sentido pues que el algoritmo converga más despacio sobre todo en un entorno como el del ejercicio, donde la parte de explotación es importante para sacar la ruta objetivo. Este factor de exploración hace que se exploren (valga la redundancia) estados poco frecuentados por lo que esas actualizaciones de Bellman sobre esos sestados son en cierta manera no necesarias. Igualemente esas actualizaciones de ploíticas afectan al tablero y alteran la convergencia dando así un resultado peor que en el anterior.

En su defensa, al explorar más podemos ver como hay flechas en una parte del tablero que antes apenas se tocaba así que en el caso de empezar en otra celda o con un factor estocástico (como en el ejercicio 2) aportaría más imformación. El agente es de esta manera más desconfiado de la política greedy.

En ambos casos se converge a los pocos episodios frente a los 500 que se ponen manualmente como cupo.

-------

# 2A Estrategía "oṕtima" en escenario estocástico

Con el factor de ruido introducido en el sistema, nos encontramos en una situación diferente que en el apartado 1 puesto que hay una probabilidad no despreciable de hacer movimientos que se podrían considerar como peligrosos.

En este caso, y sobre todo siguiendo la segunda ruta de (abajo, derecha, abajo) pasamos consistentemente muy cerca del [0,2] que es el punto donde el agente muere.

Como no depende del agente en sí el hecho de que se transforme su movimiento en uno que no desea tiene sentido desde un punto de vista humano intentar llevar un camino donde almenos tengamos la oportunidad de salvarnos ante la situación del cambio de dirección, para ello uno intentaría seguir un camino que al menos este a 1 bloque de distancia de [0,2] para eliminar el peligro de la aleatoriedad. De esta manera el camino que uno elegiría para evitar el peligro sería (derecha, abajo, derecha, abajo (hasta la fila de la gema), izquierda).

Igualmente (y de nuevo visto desde un punto de perspectiva humano) uno tendría que valorar cuanto valora el "riesgo" y el hecho de llegar en los minimos pasos posibles al objetivo (no es el caso pero uno se puede imaginar situaciones en donde hay riesgos que se tienen que categorizar como asumibles para poder maximizar la recompensa).

De esta manera el camino ahora tendría dos movimientos más para alejarnos de [0,2] asegurandonos siempre poder llegar a la gema.

# 2B Estrategia aprendida con exploración 0.15

Podemos observar, ejecutando los 50 episodios, que el agente intenta / acaba aprendiendo una política similar a la que se planteaba en el apartado anterior, puesto que lo que hace es intentar evitar esas celdas que conectan con la celda penalización para evitar dicha penalización (que nade de este nuevo factor aleatorio).

Al realizar los 500 episodios podemos ver como efectivamente la política a la que acaba convergiendo realiza un camino extremedamente similar al sugerido en el apartado 2A, ya que evita esas celdas adjacentes y toma 1 de distancia entre medias por precaución. Notar que por ejemplo esto no ocurre con la celda [0,3] probablemente porque haya sido una celda muy ligeramente explorada por la posición que tiene dentro del grid.

# Modificion 2A (exploracion)

Epsilon con caida (decay)

# Cambios y como afecta a la vaina

Se aplica la técnica de epsilon decay, de manera que se actualiza el valor de porcentaje de exploración de manera decreciente explonencial en cada episodio.

Para ello en el __init__ definimos a mayores self.epsilon_min y self.epsilon_caida que son respectivametne el minimo porcentaje de exploración y el ratio que disminuya el epsilon cada episodio.

De esta maenra empezamos con un 40% de exploración y al principio se permite que el agente explore de manera más general, pasado el tiempo se reduce de manera drástica para que el agente recorra los mejores caminos a través de la expltocación (usando ya una q-table aprendida y que no tiene acciones tan aleatorias)

vemos que cualitativamente encuentra un camino óptimo (según lo establecido en el 2A) y converge más rápido

0.15 normal -> no finaliza

Decay -> 190 episodios

Tiene sentido intuitivamente puesto que a través de la exploración y la transformación estocástica el agente ya va a realizar muchos movimientos aleatorios y explorar una cantidad relevante de nodos