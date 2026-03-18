// Automated Ticketing System - Frontend JavaScript

class TicketingApp {
    constructor() {
    this.apiBaseUrl = '/api';
        this.currentContext = null; // For handling review actions
    this.typingEl = null; // Temporary typing indicator
        this.init();
    }

    init() {
        this.setupEventListeners();
        this.loadTicketStats();
        this.scrollToBottom();
    // Live stats every 10s
    setInterval(() => this.loadTicketStats(), 10000);
    }

    setupEventListeners() {
        const chatInput = document.getElementById('chat-input');
        const sendButton = document.getElementById('send-button');
        const createTicketForm = document.getElementById('create-ticket-form');
        const cancelContextBtn = document.getElementById('cancel-context');

        // Send message on button click
        sendButton.addEventListener('click', () => this.sendMessage());

        // Auto-grow textarea and Enter behavior (Enter sends, Shift+Enter newline)
        const autoGrow = () => {
            chatInput.style.height = 'auto';
            const max = 120; // ~5 rows
            chatInput.style.height = Math.min(chatInput.scrollHeight, max) + 'px';
        };
        chatInput.addEventListener('input', autoGrow);
        autoGrow();
        chatInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                this.sendMessage();
            }
        });

        // Create ticket form submission
        createTicketForm.addEventListener('submit', (e) => {
            e.preventDefault();
            this.createTicketFromForm();
        });

        // Cancel context
        cancelContextBtn.addEventListener('click', () => this.clearContext());
    }

    async sendMessage() {
        const chatInput = document.getElementById('chat-input');
        const message = chatInput.value.trim();
        
        if (!message) return;

        // Display user message
        this.addMessage(message, 'user');
        chatInput.value = '';

        // Show loading
        this.setLoading(true);
        this.showTyping();

        try {
            const payload = {
                message: message,
                user: 'user'
            };

            console.log('🚀 sendMessage:', {
                message: message,
                currentContext: this.currentContext
            });

            // Add context if we're in a conversation workflow
            if (this.currentContext) {
                if (this.currentContext.conversation_context) {
                    // Enhanced workflow conversation context
                    payload.conversation_context = this.currentContext.conversation_context;
                    console.log('✅ Adding conversation_context to payload');
                } else if (this.currentContext.ticket_id && this.currentContext.action) {
                    // Legacy context format
                    payload.ticket_id = this.currentContext.ticket_id;
                    payload.action = this.currentContext.action;
                    console.log('✅ Adding legacy context to payload');
                }
            } else {
                console.log('❌ No currentContext available');
            }

            console.log('📤 Final payload:', payload);

            const response = await fetch(`${this.apiBaseUrl}/chat`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(payload)
            });

            const data = await response.json();

            if (response.ok) {
                this.handleChatResponse(data);
            } else {
                this.addMessage(`Error: ${data.error || 'Unknown error'}`, 'bot');
            }
        } catch (error) {
            this.addMessage(`Network error: ${error.message}`, 'bot');
        } finally {
            this.setLoading(false);
            this.hideTyping();
        }
    }

    handleChatResponse(data) {
        this.addMessage(data.response, 'bot');
        
        console.log('🔍 handleChatResponse:', {
            type: data.type,
            has_context: !!data.conversation_context,
            current_context_before: this.currentContext
        });

        // Handle different response types
        switch (data.type) {
            case 'comment_request':
                this.setContext(data.ticket_id, data.action, `Reviewing ${data.ticket_id} (${data.action})`);
                break;
            case 'comment_processed':
                this.clearContext();
                this.loadTicketStats(); // Refresh stats
                break;
            case 'ticket_created':
                this.loadTicketStats(); // Refresh stats
                break;
            case 'comment_invalid':
                // Keep context for retry
                break;
            
            // Enhanced workflow response types
            case 'approval_info_needed':
            case 'rejection_info_needed':
            case 'edit_info_needed':
                // Set context for conversation continuation
                if (data.conversation_context) {
                    this.currentContext = {
                        conversation_context: data.conversation_context
                    };
                    const actionType = data.conversation_context.review_action_type;
                    const ticketId = data.conversation_context.ticket_id;
                    
                    // Show context UI without overwriting currentContext
                    this.showContextDisplay(ticketId, actionType, `Reviewing ${ticketId} (${actionType})`);
                    console.log('✅ Set enhanced context:', this.currentContext);
                    
                    // DEBUG: Alert to confirm our fix is loaded
                    console.log('🔧 DEBUG: Enhanced context fix is active!');
                }
                break;
                
            case 'approval_completed':
            case 'rejection_completed':
            case 'edit_completed':
            case 'review_cancelled':
                this.clearContext();
                this.loadTicketStats(); // Refresh stats
                break;
                
            case 'clarification_needed':
                // Handle ticket creation or other clarification needs
                if (data.conversation_context) {
                    this.currentContext = {
                        conversation_context: data.conversation_context
                    };
                }
                break;
                
            default:
                this.clearContext();
        }

        if (Array.isArray(data.tickets)) {
            this.renderTicketList(data.tickets);
        }
    }

    addMessage(content, sender) {
        const messagesContainer = document.getElementById('chat-messages');
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${sender}-message`;
    messageDiv.setAttribute('role', 'article');
        
        const messageContent = document.createElement('div');
        messageContent.className = 'message-content';
        
        if (sender === 'bot') {
            messageContent.innerHTML = `<div class="bubble"><strong>Bot:</strong> ${this.formatMessage(content)}</div>${this.messageTimeHtml()}`;
        } else {
            messageContent.innerHTML = `<div class="bubble"><strong>You:</strong> ${this.escapeHtml(content)}</div>${this.messageTimeHtml()}`;
        }
        
        messageDiv.appendChild(messageContent);
        messagesContainer.appendChild(messageDiv);
        
        this.scrollToBottom();
    }

    renderTicketList(tickets) {
        const messagesContainer = document.getElementById('chat-messages');
        const wrapper = document.createElement('div');
        wrapper.className = 'message bot-message';

        const inner = document.createElement('div');
        inner.className = 'message-content';
        const list = document.createElement('div');
        list.className = 'ticket-list';

        tickets.slice(0, 5).forEach(t => {
            const item = document.createElement('div');
            item.className = 'ticket-item';
            const id = this.escapeHtml(t.ticket_no || '');
            const desc = this.escapeHtml((t.description || '').slice(0, 140));
            const status = this.escapeHtml(t.status || '');
            const buttons = this.renderActionButtons(t);

            // header with id and status badge
            const header = document.createElement('div');
            header.className = 'ticket-header';

            const title = document.createElement('div');
            title.className = 'ticket-title';
            title.textContent = `#${id}`;
            header.appendChild(title);

            const badge = this.statusBadge(status);
            badge.setAttribute('aria-label', `status ${status}`);
            header.appendChild(badge);

            const descDiv = document.createElement('div');
            descDiv.className = 'ticket-desc';
            descDiv.textContent = desc;

            item.appendChild(header);
            item.appendChild(descDiv);

            // Keep meta minimal or omit redundant status text
            // const meta = document.createElement('div');
            // meta.className = 'ticket-meta';
            // meta.textContent = status;
            // item.appendChild(meta);

            if (buttons) item.appendChild(buttons);
            list.appendChild(item);
        });

    // Only render the ticket list without an extra heading line
    inner.appendChild(list);
        wrapper.appendChild(inner);
    messagesContainer.appendChild(wrapper);
        this.scrollToBottom();
    }

    renderActionButtons(ticket) {
        // Show review actions when ticket is in needs-review
        if (ticket.status !== 'needs-review') return null;
        const container = document.createElement('div');
        container.className = 'ticket-actions';

    const mkBtn = (label, action) => {
            const btn = document.createElement('button');
            btn.className = `action-btn inline`;
            btn.textContent = label;
            btn.addEventListener('click', async () => {
                // Send the command directly as a message to trigger enhanced workflow
        const command = `${action} ticket ${ticket.ticket_no}`;
                this.addMessage(command, 'user');
                
                // Show loading
                this.setLoading(true);
                this.showTyping();

                try {
                    const response = await fetch(`${this.apiBaseUrl}/chat`, {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({
                            message: command,
                            user: 'user'
                        })
                    });

                    const data = await response.json();

                    if (response.ok) {
                        this.handleChatResponse(data);
                    } else {
                        this.addMessage(`Error: ${data.error || 'Unknown error'}`, 'bot');
                    }
                } catch (error) {
                    this.addMessage(`Network error: ${error.message}`, 'bot');
                } finally {
                    this.setLoading(false);
                    this.hideTyping();
                }
            });
            return btn;
        };

        container.appendChild(mkBtn('Approve', 'approve'));
        container.appendChild(mkBtn('Edit', 'edit'));
        container.appendChild(mkBtn('Reject', 'reject'));
        return container;
    }

    statusBadge(status) {
        const s = (status || '').toLowerCase();
        const span = document.createElement('span');
        span.className = `badge badge-${s.replace(/\s+/g, '-')}`;
        span.textContent = s;
        return span;
    }

    formatMessage(content) {
        // Convert newlines to <br> and preserve formatting
        return this.escapeHtml(content).replace(/\n/g, '<br>');
    }

    escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    scrollToBottom() {
        const messagesContainer = document.getElementById('chat-messages');
        messagesContainer.scrollTop = messagesContainer.scrollHeight;
    }

    setLoading(isLoading) {
        const sendButton = document.getElementById('send-button');
        if (isLoading) {
            sendButton.disabled = true;
            sendButton.innerHTML = '<div class="loading"></div>';
        } else {
            sendButton.disabled = false;
            sendButton.textContent = 'Send';
        }
    }

    showTyping() {
        const messagesContainer = document.getElementById('chat-messages');
        const typingDiv = document.createElement('div');
        typingDiv.className = 'message bot-message typing';
        typingDiv.innerHTML = `
            <div class="message-content">
                <div class="bubble">
                    <span class="typing-dots"><span></span><span></span><span></span></span>
                </div>
                ${this.messageTimeHtml()}
            </div>`;
        messagesContainer.appendChild(typingDiv);
        this.typingEl = typingDiv;
        this.scrollToBottom();
    }

    hideTyping() {
        if (this.typingEl && this.typingEl.parentNode) {
            this.typingEl.parentNode.removeChild(this.typingEl);
            this.typingEl = null;
        }
    }

    messageTimeHtml() {
        const d = new Date();
        const hh = d.getHours();
        const mm = d.getMinutes().toString().padStart(2, '0');
        const ampm = hh >= 12 ? 'PM' : 'AM';
        const h12 = ((hh + 11) % 12 + 1);
        return `<div class="message-time">${h12}:${mm} ${ampm}</div>`;
    }

    setContext(ticketId, action, displayText) {
        this.currentContext = { ticket_id: ticketId, action: action };
        this.showContextDisplay(ticketId, action, displayText);
    }

    showContextDisplay(ticketId, action, displayText) {
        const contextDiv = document.getElementById('input-context');
        const contextText = document.getElementById('context-text');
        
        contextText.textContent = displayText;
        contextDiv.style.display = 'flex';
        
        // Focus on input
        document.getElementById('chat-input').focus();
    }

    clearContext() {
        this.currentContext = null;
        document.getElementById('input-context').style.display = 'none';
    }

    async loadTicketStats() {
        try {
            const response = await fetch(`${this.apiBaseUrl}/tickets`);
            if (response.ok) {
                const tickets = await response.json();
                this.updateStats(tickets);
            }
        } catch (error) {
            console.error('Failed to load ticket stats:', error);
        }
    }

    updateStats(tickets) {
        const openCount = tickets.filter(t => t.status === 'open').length;
        const reviewCount = tickets.filter(t => t.status === 'needs-review').length;
        const closedCount = tickets.filter(t => t.status === 'closed' || t.status === 'approved').length;

        document.getElementById('open-count').textContent = openCount;
        document.getElementById('review-count').textContent = reviewCount;
        document.getElementById('closed-count').textContent = closedCount;
    }

    // Quick action functions
    async quickAction(message) {
        document.getElementById('chat-input').value = message;
        await this.sendMessage();
    }

    showCreateTicketForm() {
        document.getElementById('create-ticket-modal').style.display = 'flex';
        document.getElementById('ticket-description').focus();
    }

    closeCreateTicketModal() {
        document.getElementById('create-ticket-modal').style.display = 'none';
        document.getElementById('ticket-description').value = '';
    }

    async createTicketFromForm() {
        const description = document.getElementById('ticket-description').value.trim();
        
        if (description.length < 10) {
            alert('Please provide a more detailed description (at least 10 characters).');
            return;
        }

        this.closeCreateTicketModal();
        document.getElementById('chat-input').value = `New ticket: ${description}`;
        await this.sendMessage();
    }
}

// Global functions for onclick handlers
function quickAction(message) {
    window.app.quickAction(message);
}

function showCreateTicketForm() {
    window.app.showCreateTicketForm();
}

function closeCreateTicketModal() {
    window.app.closeCreateTicketModal();
}

// Initialize the app when the page loads
document.addEventListener('DOMContentLoaded', () => {
    window.app = new TicketingApp();
});

// Handle modal click outside to close
document.addEventListener('click', (e) => {
    const modal = document.getElementById('create-ticket-modal');
    if (e.target === modal) {
        closeCreateTicketModal();
    }
});
